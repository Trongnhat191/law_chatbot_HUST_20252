import gradio as gr
import os
import requests
from dotenv import load_dotenv

load_dotenv()

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://fastapi:8002")


def respond(message, history, sessions, current_name):
    session = sessions.get(current_name, {"session_id": "", "history": []})
    session_id = session.get("session_id", "")

    try:
        payload = {
            "query": message,
            "top_k": 10,
            "alpha": 0.7,
            "session_id": session_id,
        }
        resp = requests.post(f"{FASTAPI_URL}/query_flow", json=payload, timeout=120)
        resp.raise_for_status()
        result = resp.json()

        answer = result.get("answer", "Không nhận được phản hồi.")
        new_session_id = result.get("session_id", session_id)

        new_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
        sessions[current_name] = {
            "session_id": new_session_id,
            "history": new_history,
        }
    except requests.exceptions.ConnectionError:
        answer = "Không thể kết nối đến FastAPI."
        new_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
    except Exception as e:
        answer = f"Đã xảy ra lỗi: {str(e)}"
        new_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]

    return "", new_history, dict(sessions)


def new_session(sessions):
    name = f"Phiên {len(sessions) + 1}"
    sessions[name] = {"session_id": "", "history": []}
    return name, dict(sessions), [], gr.update(choices=list(sessions.keys()), value=name)


def switch_session(name, sessions):
    if name in sessions:
        session_data = sessions[name]
        history = session_data.get("history", [])
        if not history and session_data.get("session_id"):
            try:
                resp = requests.get(
                    f"{FASTAPI_URL}/session_history",
                    params={"session_id": session_data["session_id"]},
                    timeout=10,
                )
                if resp.ok:
                    api_history = resp.json().get("history", [])
                    if api_history:
                        history = [
                            {"role": m["role"], "content": m["content"]}
                            for m in api_history
                        ]
                        sessions[name]["history"] = list(history)
            except Exception:
                pass
    else:
        history = []
    return history, name


def delete_session(name, sessions):
    if name in sessions:
        del sessions[name]
    remaining = list(sessions.keys())
    if not remaining:
        name = "Phiên 1"
        sessions[name] = {"session_id": "", "history": []}
    else:
        name = remaining[0]
    return name, dict(sessions), sessions[name].get("history", []), gr.update(choices=list(sessions.keys()), value=name)


with gr.Blocks(title="Chatbot Pháp Luật", fill_height=True) as demo:
    default_name = "Phiên 1"
    sessions_state = gr.State(value={default_name: {"session_id": "", "history": []}})
    current_session = gr.State(value=default_name)

    gr.Markdown("# Chatbot Pháp Luật")
    gr.Markdown("Hỏi đáp pháp luật Việt Nam - RAG (Weaviate + Neo4j) + Groq LLM")

    with gr.Row():
        session_dropdown = gr.Dropdown(
            choices=[default_name],
            value=default_name,
            label="Chọn phiên",
            interactive=True,
            scale=3,
        )
        new_btn = gr.Button("+ Tạo phiên mới", scale=1, variant="primary")
        delete_btn = gr.Button("Xoá phiên", scale=1, variant="stop")

    chatbot = gr.Chatbot(
        label="Hội thoại",
        height=500,
    )

    msg = gr.Textbox(
        label="Nhập câu hỏi",
        placeholder="Ví dụ: Điều khiển xe máy sau khi uống rượu bia bị phạt gì?",
        submit_btn=True,
    )

    gr.Examples(
        examples=[
            ["Điều khiển xe máy sau khi uống rượu bia bị phạt gì?"],
            ["Tốc độ tối đa trên đường cao tốc là bao nhiêu?"],
            ["Điều kiện để được cấp giấy phép lái xe hạng B1?"],
        ],
        inputs=[msg],
    )

    msg.submit(
        fn=respond,
        inputs=[msg, chatbot, sessions_state, current_session],
        outputs=[msg, chatbot, sessions_state],
    )

    new_btn.click(
        fn=new_session,
        inputs=[sessions_state],
        outputs=[current_session, sessions_state, chatbot, session_dropdown],
    )

    delete_btn.click(
        fn=delete_session,
        inputs=[current_session, sessions_state],
        outputs=[current_session, sessions_state, chatbot, session_dropdown],
    )

    session_dropdown.change(
        fn=switch_session,
        inputs=[session_dropdown, sessions_state],
        outputs=[chatbot, current_session],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
