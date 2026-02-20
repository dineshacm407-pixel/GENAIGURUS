from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from groq import Groq
import os
import re
from dotenv import load_dotenv

# 1. SETUP & CONFIGURATION
load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 2. DATA MODELS
class CodeReviewRequest(BaseModel):
    code: str
    language: str
    focus_areas: list

class CodeReviewResponse(BaseModel):
    review: str
    rewritten_code: str
    stats: dict

# 3. HELPER FUNCTION TO FIND FRONTEND
def get_frontend_path(filename):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_frontend = os.path.join(current_dir, "..", "frontend", filename)
    same_folder = os.path.join(current_dir, filename)
    if os.path.exists(parent_frontend):
        return parent_frontend
    return same_folder

# 4. ROUTES
@app.get("/", response_class=HTMLResponse)
async def serve_tool():
    path = get_frontend_path("index.html")
    try:
        with open(path, "r", encoding='utf-8') as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content=f"<h1>System Error</h1><p>Not found at {path}</p>", status_code=404)

@app.post("/api/review", response_model=CodeReviewResponse)
async def review_code(request: CodeReviewRequest):
    if not request.code.strip():
        raise HTTPException(status_code=400, detail="Code cannot be empty")

    focus_str = ", ".join(request.focus_areas)
    
    # Updated Prompt to force the [REWRITE] tags
    prompt = f"""You are an expert code reviewer. 
    Analyze this {request.language} code focusing on {focus_str}.
    
    Format your response in TWO parts:
    1. A Markdown review with Summary and Detailed Issues ([Critical], [High], [Medium], [Low]).
    2. Provide ONLY the full corrected code inside [REWRITE] tags like this: 
       [REWRITE]
       // corrected code here
       [/REWRITE]
    
    Code to analyze:
    {request.code}
    """

    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.2, # Lower temperature for more stable code generation
            max_tokens=3000,
        )
        
        full_text = chat_completion.choices[0].message.content
        
        # Extract the code between [REWRITE] tags
        code_match = re.search(r"\[REWRITE\](.*?)\[/REWRITE\]", full_text, re.DOTALL)
        rewritten = code_match.group(1).strip() if code_match else ""
        
        # Clean the review text so user doesn't see the tags
        clean_review = re.sub(r"\[REWRITE\].*?\[/REWRITE\]", "", full_text, flags=re.DOTALL)

        return {
            "review": clean_review,
            "rewritten_code": rewritten,
            "stats": {
                "critical": len(re.findall(r"Critical", full_text, re.I)),
                "high": len(re.findall(r"High", full_text, re.I))
            }
        }
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)