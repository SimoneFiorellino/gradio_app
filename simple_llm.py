import gradio as gr
from langchain_openai import ChatOpenAI


QWEN_MODEL_ID = "qwen2.5:1.5b"
OLLAMA_CONFIG = {
    "base_url": "http://localhost:11434/v1",
    "api_key": "ollama",
}

GENERATION_PARAMS = {
    "temperature": 0.3,
    "max_tokens": 512,
}


def initialize_model(model_id: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_id,
        base_url=OLLAMA_CONFIG["base_url"],
        api_key=OLLAMA_CONFIG["api_key"],
        temperature=GENERATION_PARAMS["temperature"],
        max_tokens=GENERATION_PARAMS["max_tokens"],
    )


llm = initialize_model(QWEN_MODEL_ID)


def generate_response(user_prompt: str) -> str:
    if not user_prompt or not user_prompt.strip():
        return "Please enter a prompt."

    try:
        response = llm.invoke(user_prompt.strip())
        return response.content
    except Exception as exc:
        return f"LLM request failed: {exc}"


demo = gr.Interface(
    fn=generate_response,
    inputs=gr.Textbox(
        lines=6,
        label="Prompt",
        placeholder="Ask the local Qwen model something...",
    ),
    outputs=gr.Textbox(lines=10, label="Response"),
    title="Simple Local LLM",
    description="Send a prompt to the local Ollama-served Qwen model.",
)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7862)
