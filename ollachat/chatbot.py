import os
import json
import datetime
import time
import requests

import streamlit as st
import ollama


@st.cache_data
def get_ollama_models():
    try:
        return ollama.list()["models"]
    except Exception:
        st.warning("Please make sure Ollama is installed first. See https://ollama.ai for more details.")
        st.stop()

@st.cache_data
def get_all_ollama_models():
    try:
        response = requests.get("https://ollama.com/library")
        response.raise_for_status()
        # Parse the HTML to find model names
        models = []
        for line in response.text.split('\n'):
            if 'href="/library/' in line:
                model_name = line.split('href="/library/')[1].split('"')[0]
                models.append(model_name)
        return models
    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to Ollama library: {e}")
        return []





def st_ollama(model_name, user_question, chat_history_key):

    # Use chat_data in session state for messages
    if "chat_data" not in st.session_state:
        st.session_state["chat_data"] = []

    print_chat_history_timeline("chat_data")
        
    # run the model
    if user_question:
        st.session_state["chat_data"].append({"content": f"{user_question}", "role": "user"})
        with st.chat_message("question", avatar="🧑‍🚀"):
            st.write(user_question)

        messages = [dict(content=message["content"], role=message["role"]) for message in st.session_state["chat_data"]]

        start_time = time.time() # Start timer here

        def llm_stream(model_name, messages, start_time):
            response = ollama.chat(model_name, messages, stream=True)
            full_response = ""
            with st.chat_message("response", avatar="🤖"):
                chat_box = st.empty()
                spinner_placeholder = st.empty()
                for chunk in response:
                    content = chunk['message']['content']
                    full_response += content
                    chat_box.markdown(full_response)
                    elapsed_time = time.time() - start_time
                    spinner_placeholder.text(f'Thinking... {elapsed_time:.2f} seconds')
            return full_response, elapsed_time # Return elapsed_time as well

        # streaming response
        response_message, final_elapsed_time = llm_stream(model_name, messages, start_time)

        st.session_state["chat_data"].append({"content": f"{response_message}\n\n*Generated in {final_elapsed_time:.2f} seconds*", "role": "assistant"})
        
        # Save conversation after response is generated
        save_conversation(model_name, chat_history_key)


def print_chat_history_timeline(chat_history_key):
    for message in st.session_state[chat_history_key]:
        role = message["role"]
        if role == "user":
            with st.chat_message("user", avatar="🧑‍🚀"):
                question = message["content"]
                st.markdown(f"{question}", unsafe_allow_html=True)
        elif role == "assistant":
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(message["content"], unsafe_allow_html=True)


# -- helpers --


def assert_models_installed(ollama_models):
    if len(ollama_models) < 1:
        st.sidebar.warning("No models found. Please install at least one model e.g. `ollama run llama2`")
        st.stop()


def select_model(ollama_models):
    
    model_names = [model["name"] for model in ollama_models if "embed" not in model["name"]]
    
    # Remove initialization of "llm_name" in session state to avoid conflict
    
    # Load previously selected model from session state
    if "selected_model" not in st.session_state or not st.session_state["selected_model"]:
        if len(model_names) > 0:
            st.session_state["selected_model"] = model_names[0]

    # Use key "selected_model" for selectbox to avoid conflict with session state keys
    selected_model = st.sidebar.selectbox(
        f"Choose Agent (available {len(model_names)})", 
        [""] + model_names, 
        key="selected_model"
    )
    
    # Do NOT set st.session_state["selected_model"] here, selectbox updates it automatically

    if selected_model:
        # llm details object
        llm_details = [model for model in ollama_models if model["name"] == selected_model][0]

        # convert size in llm_details from bytes to GB (human-friendly display)
        if type(llm_details["size"]) != str:
            llm_details["size"] = f"{round(llm_details["size"] / 1e9, 2)} GB"

        # display llm details
        with st.expander("LLM Details"):
            st.write(llm_details)

        return selected_model


def generate_chat_name(chat_data, llm_name):
    """Generate a filename based on the first user question."""
    if not chat_data:
        return "empty_chat"
    
    # Find the first user message
    first_user_msg = None
    for msg in chat_data:
        if msg.get("role") == "user":
            first_user_msg = msg.get("content", "").strip()
            break
    
    if not first_user_msg:
        # Fallback to timestamp if no user message
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"chat_{timestamp}"
    
    # Clean the first user message to make it filesystem-safe
    # Remove special characters and limit length
    clean_name = "".join(c for c in first_user_msg if c.isalnum() or c in (' ', '-', '_')).strip()
    clean_name = clean_name.replace(" ", "_").lower()
    
    # Limit length to prevent overly long filenames
    if len(clean_name) > 50:
        clean_name = clean_name[:50]
    
    # Ensure it's not empty
    if not clean_name:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"chat_{timestamp}"
    
    return clean_name


def save_conversation(llm_name, conversation_key):

    OUTPUT_DIR = "llm_conversations"
    OUTPUT_DIR = os.path.join(os.getcwd(), OUTPUT_DIR)

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    

    # Save current chat data to file with LLM-generated name
    if "chat_data" in st.session_state and st.session_state["chat_data"]:
        if "current_chat" not in st.session_state or not st.session_state["current_chat"]:
            # Generate new name for new conversation
            chat_name = generate_chat_name(st.session_state["chat_data"], llm_name)
            st.session_state["current_chat"] = f"{chat_name}.json"
        
        filename = os.path.join(OUTPUT_DIR, st.session_state["current_chat"])
        with open(filename, "w") as f:
            json.dump(st.session_state["chat_data"], f, indent=4)

    # Update session state for current conversation key
    if "current_chat" in st.session_state and st.session_state["current_chat"]:
        conversation_key = st.session_state["current_chat"]
    else:
        conversation_key = f"model_{llm_name}"

    # Show chat history in sidebar
    st.sidebar.markdown("### Chat History")
    if "chat_data" in st.session_state and st.session_state["chat_data"]:
        # Get first user message for summary
        first_user_msg = None
        for message in st.session_state["chat_data"]:
            if message["role"] == "user":
                first_user_msg = message["content"]
                break
        
        if first_user_msg:
            # Create 3-4 word summary from first user message
            words = first_user_msg.split()[:4]
            summary = " ".join(words)
            if len(first_user_msg.split()) > 4:
                summary += "..."
            st.sidebar.markdown(f"**Current**: {summary}")
        else:
            st.sidebar.markdown("_Empty chat_")
    else:
        st.sidebar.markdown("_Empty chat_")


if __name__ == "__main__":

    st.set_page_config(layout="wide", page_title="Ollama Chat", page_icon="🦙")

    

    st.markdown("""
        <style>
            /* Remove top margin from sidebar header */
            [data-testid="stSidebar"] h2 {
                margin-top: -10px;
                padding-top: -10px;
            }
        </style>
        """, unsafe_allow_html=True)

    st.sidebar.header("Ollama Chat 🦙")

    OLLAMA_MODELS = get_ollama_models()
    ALL_OLLAMA_MODELS = get_all_ollama_models()

    llm_name = select_model(OLLAMA_MODELS)
    
    assert_models_installed(OLLAMA_MODELS)
    
    if not llm_name: st.stop()

    st.sidebar.markdown("---")
    st.sidebar.subheader("Download Models")
    
    if ALL_OLLAMA_MODELS:
        selected_download_model = st.sidebar.selectbox(
            "Select a model to download:",
            [""] + ALL_OLLAMA_MODELS,
            key="download_model_selectbox"
        )

        if selected_download_model:
            if st.sidebar.button(f"Download {selected_download_model}"):
                progress_text = f"Downloading {selected_download_model}... Please wait."
                my_bar = st.sidebar.progress(0, text=progress_text)
                try:
                    # Ollama pull streams progress, so we can update the progress bar
                    for progress in ollama.pull(selected_download_model, stream=True):
                        if "total" in progress and "completed" in progress:
                            total = progress["total"]
                            completed = progress["completed"]
                            if total > 0:
                                percent_complete = int((completed / total) * 100)
                                my_bar.progress(percent_complete, text=f"{progress_text} {percent_complete}%")
                        elif "status" in progress:
                            my_bar.progress(0, text=progress["status"])

                    my_bar.progress(100, text=f"Successfully downloaded {selected_download_model}!")
                    st.sidebar.success(f"Successfully downloaded {selected_download_model}!")
                    st.cache_data.clear() # Clear cache to refresh model list
                    st.rerun() # Rerun to update the model list
                except Exception as e:
                    st.sidebar.error(f"Error downloading model: {e}")
                finally:
                    my_bar.empty() # Clear the progress bar after completion or error
    else:
        st.sidebar.info("Could not fetch online models. Check your internet connection or try again later.")

    conversation_key = f"model_{llm_name}"
    if "chat_input_key_suffix" not in st.session_state:
        st.session_state.chat_input_key_suffix = 0

    # Display current agent near input box
    st.markdown(f"**Current Agent:** `{llm_name}`")
    
    # Conditionally render the chat input to force reset
    if st.session_state.chat_input_key_suffix % 2 == 0:
        prompt = st.chat_input("Ask a question ...", key=f"chat_input_{st.session_state.chat_input_key_suffix}")
    else:
        prompt = st.chat_input("Ask a question ...", key=f"chat_input_{st.session_state.chat_input_key_suffix}")

    st_ollama(llm_name, prompt, conversation_key)
    
    if "chat_data" in st.session_state and st.session_state["chat_data"]:
        col1, col2 = st.sidebar.columns(2)
        with col1:
            clear_conversation = st.button("Clear chat")
            if clear_conversation:
                st.session_state["chat_data"] = []
                st.session_state.chat_input_key_suffix += 1 # Increment key to force re-render
                st.rerun()
        with col2:
            delete_conversation = st.button("Delete Chat")
            if delete_conversation:
                if "current_chat" in st.session_state and st.session_state["current_chat"]:
                    OUTPUT_DIR = "llm_conversations"
                    file_path = os.path.join(OUTPUT_DIR, st.session_state["current_chat"])
                    if os.path.exists(file_path):
                        os.remove(file_path)
                st.session_state["chat_data"] = []
                st.session_state["current_chat"] = None
                st.session_state.chat_input_key_suffix += 1 # Increment key to force re-render
                st.rerun()

    # Save conversation to file
    save_conversation(llm_name, conversation_key)

    # Load saved conversations
    OUTPUT_DIR = "llm_conversations"
    OUTPUT_DIR = os.path.join(os.getcwd(), OUTPUT_DIR)

    saved_conversations = []
    if os.path.exists(OUTPUT_DIR):
        for file in os.listdir(OUTPUT_DIR):
            if file.endswith(".json"):
                saved_conversations.append(file)

    st.sidebar.markdown("### Saved Conversations")

    # Show chat headers as clickable buttons
    for conv_file in saved_conversations:
        conv_name = conv_file[:-5].replace("_", " ")  # remove .json extension and replace underscores
        if st.sidebar.button(conv_name, key=f"conv_button_{conv_file}"):
            conversation_path = os.path.join(OUTPUT_DIR, conv_file)
            with open(conversation_path, "r") as f:
                loaded_chat = json.load(f)
            st.session_state["current_chat"] = conv_file
            st.session_state["chat_data"] = loaded_chat
            st.rerun()

    if st.sidebar.button("New Chat", key="new_chat_button"):
        st.session_state["current_chat"] = None
        st.session_state["chat_data"] = []
        st.rerun()