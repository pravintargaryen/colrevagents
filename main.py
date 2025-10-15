from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import dspy
import os
import requests

# Load environment variables
load_dotenv()

app = FastAPI(
    title="Colrev Crossref Agentic API",
    description="A simple API serving a Crossref Agent",
    version="1.0.0"
)

# ----------------------------
# Utility: Get Crossref Metadata
# ----------------------------
# Defining Tools
def crossref_search_json():
    url = f"https://api.crossref.org/works?query=lung%20cancer&rows=5"
    response = requests.get(url)
    
    if response.status_code != 200:
        return JSONResponse({"error": "Failed to fetch from Crossref."}, status=response.status_code)

    data = response.json()
    items = data.get("message", {}).get("items", [])
    
    # Filter essential info
    essentials = []
    for item in items:
        essentials.append({
            "doi": item.get("DOI"),
            "title": item.get("title", ["Untitled"])[0],
            "publisher": item.get("publisher"),
            "type": item.get("type"),
            "published": item.get("published-print", {}).get("date-parts", [[None]])[0],
            "page": item.get("page"),
            "reference_count": item.get("reference-count", 0),
            "url": item.get("URL"),
        })
        

    return JSONResponse({"results": essentials})

# ----------------------------
# DSPy Agent Definition
# ----------------------------
class CrossrefService(dspy.Signature):
    """
    You are a Crossref agent that fetches the results from crossref api endpoint based on the given query.
    You can use the given tools to complete user requests.
    """
    process_result: str = dspy.OutputField(
        desc="Message summarizing the API request result."
    )


# ----------------------------
# DSPy Configuration
# ----------------------------
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Missing GOOGLE_API_KEY or GEMINI_API_KEY in environment!")

# Configure Gemini as the LM backend for DSPy
dspy.configure(lm=dspy.LM("gemini/gemini-2.5-flash"))

# Create the DSPy ReAct agent
agent = dspy.ReAct(CrossrefService, tools=[crossref_search_json])
dspy_program = dspy.asyncify(agent)

# ----------------------------
# FastAPI Endpoint
# ----------------------------
@app.get("/crossref")
async def crossref():
    """Run the DSPy Crossref API Agent"""
    try:
        result = await dspy_program()
        return {"status": "success", "data": result.toDict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)