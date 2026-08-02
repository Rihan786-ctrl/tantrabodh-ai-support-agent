from typing import TypedDict
from langchain_ollama import ChatOllama
from schema import ResolutionResponse
from retriever import setup_retriever

# 1. State Structure (Added 'feedback' to teach the LLM on retries)
class AgentState(TypedDict):
    question: str
    classification: str
    context: str
    final_output: dict
    generation_attempts: int
    feedback: str # <-- NEW

retriever = setup_retriever()
model = ChatOllama(model="qwen2.5:3b", temperature=0)
structured_model = model.with_structured_output(ResolutionResponse, method="json_schema")

# 2. Node: Triage
# 2. Node: Triage
def triage_node(state: AgentState):
    print("\n--- NODE: TRIAGE ---")
    question = state["question"]
    prompt = f"""Classify the following user request into ONE of these exactly: "answerable", "requires clarification", "requires escalation", or "out of scope".

    Rules:
    - "answerable": A specific support question with enough detail to search a knowledge base.
    - "requires clarification": Vague questions (e.g., "How do I fix the error?", "It's broken") where the specific feature, context, or error code is missing.
    - "requires escalation": The user explicitly asks for a human, or says previous troubleshooting steps failed.
    - "out of scope": Asking for refunds, billing assistance, writing code, or unrelated topics.
    
    Request: {question}
    
    Respond with ONLY the exact category string in lowercase."""
    
    classification = model.invoke(prompt).content.strip().lower()
    
    valid_classes = ["answerable", "requires clarification", "requires escalation", "out of scope"]
    if classification not in valid_classes:
         classification = "requires clarification" 
         
    print(f"Classification: {classification}")
    return {"classification": classification, "generation_attempts": 0, "feedback": ""}

# 3. Node: Retrieval
def retrieve_node(state: AgentState):
    print("--- NODE: RETRIEVAL ---")
    docs = retriever.invoke(state["question"])
    context = "\n\n".join([f"Source: {d.metadata['source']}\nContent: {d.page_content}" for d in docs])
    return {"context": context}

# 4. Node: Generation
# 4. Node: Generation
def generate_node(state: AgentState):
    attempts = state.get("generation_attempts", 0)
    print(f"--- NODE: GENERATION (Attempt {attempts + 1}) ---")
    
    feedback = state.get("feedback", "")
    feedback_prompt = f"\nCRITICAL FEEDBACK: {feedback}\n" if feedback else ""
    
    if state["classification"] != "answerable":
        prompt = f"""Generate a safe JSON response for a request classified as '{state["classification"]}'.
        Request: {state["question"]}
        Set 'requires_human' to true. Leave 'sources' empty ([])."""
    else:
        prompt = f"""You are a technical support agent. Answer using ONLY the context provided.
{feedback_prompt}
Context: 
{state["context"]}

Question: 
{state["question"]}

CRITICAL INSTRUCTIONS:
1. You MUST include at least one source in the 'sources' array. 
2. The 'sources' array MUST contain objects with 'document' and 'passage' keys.

EXAMPLE OUTPUT:
{{
    "classification": "answerable",
    "answer": "Check your timezone settings.",
    "sources": [
        {{
            "document": "03_workspace_settings_and_timezones.md",
            "passage": "One-time exports store an absolute timestamp."
        }}
    ],
    "confidence": 0.95,
    "requires_human": false,
    "reason": "Matches timezone export logic."
}}"""
        
    response = structured_model.invoke(prompt)
    return {"final_output": response.model_dump(), "generation_attempts": attempts + 1}

# 5. Node: Verification
def verify_node(state: AgentState):
    print("--- NODE: VERIFICATION ---")
    output = state.get("final_output", {})
    
    # Check if the model forgot to add sources for an answerable question
    if state["classification"] == "answerable" and not output.get("sources"):
        print("Verification Failed: Answerable query generated no sources.")
        # Pass this feedback to the LLM so it fixes it on the next loop!
        return {"feedback": "YOUR PREVIOUS RESPONSE WAS REJECTED. YOU MUST INCLUDE AT LEAST ONE ITEM IN THE 'sources' ARRAY. DO NOT LEAVE IT EMPTY."}
        
    print("Verification Passed.")
    return {"feedback": "passed"}

# 6. Edge Logic: Triage Router
def route_triage(state: AgentState):
    if state["classification"] == "answerable":
        return "retrieve"
    return "generate"

# 7. Edge Logic: Verification Router
def route_verify(state: AgentState):
    feedback = state.get("feedback", "")
    attempts = state.get("generation_attempts", 0)

    if feedback == "passed":
        return "end"
    elif attempts < 2:
        print("-> Routing back to Generate (Retry)")
        return "generate"
    else:
        print("-> Max retries hit. Routing to Safe Failure.")
        # Safe failure override
        state["final_output"]["answer"] = "I am unable to verify the correct information. Escalating to a human."
        state["final_output"]["requires_human"] = True
        return "end"