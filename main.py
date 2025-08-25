from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.tools.reasoning import ReasoningTools
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import os
import uvicorn

app = FastAPI(title="Agno Agent API")

# Configurar o agente com OpenRouter
agent = Agent(
    model=OpenRouter(id="gpt-4o"),  # ou qualquer modelo do OpenRouter
    tools=[ReasoningTools(add_instructions=True)],
    instructions=["Be helpful and concise", "Use reasoning when needed"],
    markdown=True,
)

@app.get("/")
async def root():
    return {"message": "Agno Agent is running!"}

@app.post("/chat")
async def chat(message: dict):
    try:
        user_message = message.get("message", "")
        response = agent.run(user_message)
        return JSONResponse(content={"response": response.content})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
