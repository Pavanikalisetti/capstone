import gradio as gr
import sys
import traceback

try:
    from agent import get_agent_response
    print("Agent imported successfully", flush=True)
except Exception as e:
    print(f"Failed to import agent: {e}", flush=True)
    traceback.print_exc()
    sys.exit(1)

def create_test_interface():
    try:
        with gr.Blocks(title="🤖 Chatbot with Knowledge Base") as demo:
            gr.Markdown("# 🤖 Chatbot with Knowledge Base")
            
            history = gr.Chatbot(
                elem_id="chatbot",
                label="Chat",
                show_label=False,
                height=500,
                scale=1,
                type='messages'
            )
            
            msg = gr.Textbox(
                label="Message",
                placeholder="Ask me anything...",
                show_label=False,
                container=False,
                scale=7
            )
            
            css = """
            #chatbot {
                height: 500px;
            }
            .gradio-container {
                max-width: 900px;
                margin: auto;
            }
            """
            demo.css = css
            
            with gr.Row():
                submit_btn = gr.Button("Send", variant="primary", scale=1)
                gr.ClearButton([msg, history], value="Clear Chat", scale=1)
            
            def user_submit(message, history):
                if not message:
                    return "", history
                history = history + [{"role": "user", "content": message}]
                return "", history
            
            def call_agent_sync(history):
                print(f"call_agent_sync called with history length: {len(history)}", flush=True)
                if not history or history[-1]["role"] != "user":
                    return history
                
                user_message = history[-1]["content"]
                chat_history = history[:-1]
                
                print(f"Calling agent with message: {user_message}", flush=True)
                try:
                    import asyncio
                    response = asyncio.run(get_agent_response(user_message, chat_history))
                    print(f"Agent response received: {response[:100]}", flush=True)
                except Exception as e:
                    print(f"Error calling agent: {e}", flush=True)
                    traceback.print_exc()
                    response = f"Error: {str(e)}"
                
                history.append({"role": "assistant", "content": response})
                return history

            submit_btn.click(user_submit, [msg, history], [msg, history]).then(
                call_agent_sync, history, history
            )
        
        print("Interface created successfully", flush=True)
        return demo
    except Exception as e:
        print(f"Failed to create interface: {e}", flush=True)
        traceback.print_exc()
        raise

if __name__ == "__main__":
    print("Starting app...", flush=True)
    try:
        app = create_test_interface()
        print("App created, launching...", flush=True)
        app.launch(
            server_name="127.0.0.1",
            server_port=8080,
            share=False,
        )
        print("App launched successfully!", flush=True)
    except Exception as e:
        print(f"Failed to start app: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)
