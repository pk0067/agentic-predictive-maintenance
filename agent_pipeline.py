import os
import pickle
import pandas as pd
from langchain_mistralai import ChatMistralAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Dict, Any
from langgraph.checkpoint.memory import MemorySaver

# 1 State Definition


class MaintenanceState(TypedDict):
    telemetry: Dict[str, float]
    is_anomaly: bool
    failure_type: str
    troubleshooting_sop: str
    final_report: str

# 2 State node functions


def sensor_monitoring_node(state: MaintenanceState) -> Dict[str, Any]:
    telemetry = state.get("telemetry", {})
    with open("maintenance_model.pkl", "rb") as f:
        model = pickle.load(f)
    input_df = pd.DataFrame([state["telemetry"]])
    prediction = model.predict(input_df)[0]

    failure_label = "None"
    if prediction == 1:
        if (state["telemetry"]["Air_Temperature_K"] > 303) | (state["telemetry"]["Torque_Nm"] > 50):
            failure_label = "High Heat Failure"
        elif state["telemetry"]["Tool_Wear_min"] > 220:
            failure_label = "Excessive Tool Wear"

    return {"is_anamoly": bool(prediction == 1), "failure_type": failure_label}


def diagnostics_node(state: MaintenanceState) -> Dict[str, Any]:
    if not state['is_anomaly']:
        return {"troubleshooting_sop": "System running at baseline specs. No intervention required."}

    # Re-initialize local HF embedding framework to look up the document chunk
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2")
    vector_store = Chroma(persist_directory="./chroma_db",
                          embedding_function=embeddings)
    docs = vector_store.similarity_search(state['failure_type'], k=1)

    return {"troubleshooting_sop": docs[0].page_content if docs else "No standard operating procedures found."}


def synthesis_node(state: MaintenanceState) -> Dict[str, Any]:
    # LLM Inference Layer using Mistral
    llm = ChatMistralAI(
        model="mistral-large-latest",
        temperature=0,
        mistral_api_key=os.getenv("MISTRAL_API_KEY")
    )

    prompt = f"""
    You are an expert Reliability Engineer AI. Generate an emergency maintenance report ticket based on the data below.
    
    Telemetry Log: {state['telemetry']}
    Identified Incident Category: {state['failure_type']}
    Extracted Standard Operating Procedure: {state['troubleshooting_sop']}
    
    Format your response cleanly:
    ### EMERGENCY MAINTENANCE TICKET ###
    - Status Alert Level: (Critical / Info)
    - Root Diagnostic: 
    - Execution Directives: (Provide a bulleted list of step-by-step instructions derived from the SOP context)
    """
    response = llm.invoke(prompt)
    return {"final_report": response.content}

# 3. Dynamic Router Edge logic


def route_based_on_health(state: MaintenanceState) -> str:
    if state.get('is_anomaly', False):
        return "diagnose"
    return "synthesize"


# 4. Compiling the Graph Configuration
workflow = StateGraph(MaintenanceState)
workflow.add_node("monitor", sensor_monitoring_node)
workflow.add_node("diagnose", diagnostics_node)
workflow.add_node("synthesize", synthesis_node)

workflow.add_edge(START, "monitor")
workflow.add_conditional_edges("monitor", route_based_on_health, {
                               "diagnose": "diagnose", "synthesize": "synthesize"})
workflow.add_edge("diagnose", "synthesize")
workflow.add_edge("synthesize", END)
memory = MemorySaver()

app = workflow.compile(checkpointer=memory)
