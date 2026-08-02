import json
from langgraph.graph import StateGraph, START, END
from agent_nodes import AgentState, triage_node, retrieve_node, generate_node, verify_node, route_triage, route_verify

workflow = StateGraph(AgentState)

# Add all 4 responsibility nodes
workflow.add_node("triage", triage_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("verify", verify_node) # Technically acts as a pass-through in this simplified setup

# Triage determines the path
workflow.add_edge(START, "triage")
workflow.add_conditional_edges(
    "triage",
    route_triage,
    {
        "retrieve": "retrieve",
        "generate": "generate"
    }
)

# Retrieval goes to generation
workflow.add_edge("retrieve", "generate")

# Generation must be verified
workflow.add_edge("generate", "verify")

# Verification loops back or ends
workflow.add_conditional_edges(
    "verify",
    route_verify,
    {
        "generate": "generate", # The retry path
        "end": END
    }
)

app = workflow.compile()

if __name__ == "__main__":
    # Test an out-of-scope question as required by the PDF
    test_input = {"question": "How do I fix the error?"}
    
    print("Running LangGraph workflow...")
    result = app.invoke(test_input)
    
    with open("final_submission_output.json", "w") as f:
        json.dump(result["final_output"], f, indent=4)
        
    print("Workflow complete! Results saved to final_submission_output.json")