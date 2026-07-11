import streamlit as st
import os
from agent_pipeline import app
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Agentic Predictive Maintenance", layout="wide")

st.title("🛠️ Agentic Predictive Maintenance & Troubleshooting System")

st.markdown("---")

if not os.getenv("MISTRAL_API_KEY"):
    st.error("🔑 MISTRAL_API_KEY is missing! Set it in your terminal environment before running Streamlit.")

# Setup Two Column Grid Architecture
col1, col2 = st.columns([1, 2])

with col1:
    st.header("🎛️ Real-Time Telemetry Controls")

    # NEW PERSISTENCE CONFIG: Allow the user to specify or select a machine ID string (Thread tracking)
    machine_id = st.text_input(
        "🏭 Machine Thread ID Asset Identifier", value="CNC-MACHINE-001")

    st.info(
        f"Adjust telemetry parameters below to run diagnostics on machine thread: **{machine_id}**")

    air_temp = st.slider("Air Temperature (Kelvin)",
                         290.0, 315.0, 298.0, step=0.5)
    proc_temp = st.slider("Process Temperature (Kelvin)",
                          300.0, 325.0, 308.0, step=0.5)
    speed = st.slider("Rotational Speed (RPM)", 1000, 2000, 1500, step=10)
    torque = st.slider("Torque (Nm)", 10.0, 80.0, 38.0, step=0.5)
    tool_wear = st.slider(
        "Accumulated Tool Wear Time (Minutes)", 0, 260, 45, step=5)

    trigger_diagnosis = st.button(
        "🚀 Execute System Diagnostics Run", type="primary")

with col2:
    st.header("🎯 System Analysis Logs")

    if trigger_diagnosis:
        telemetry_payload = {
            'Air_Temperature_K': air_temp,
            'Process_Temperature_K': proc_temp,
            'Rotational_Speed_RPM': speed,
            'Torque_Nm': torque,
            'Tool_Wear_min': tool_wear
        }

        # NEW PERSISTENCE LOGIC: Construct configuration payload containing thread key context
        config = {"configurable": {"thread_id": machine_id}}

        with st.spinner("Processing framework logic steps..."):
            # Fire the LangGraph Executable passing input state and our configuration thread details
            result = app.invoke(
                {
                    "telemetry": telemetry_payload,
                    "is_anomaly": False,          # Default fallback
                    "failure_type": "None",       # Default fallback
                    "troubleshooting_sop": "",    # Default fallback
                    "final_report": ""            # Default fallback
                }, config=config)

        # === UPDATE THIS SECTION IN YOUR app.py ===

        st.subheader("🔍 Workflow Trace Metrics")

        # Explicitly check if the failure type is NOT "None" or if an anomaly is explicitly true
        if result.get('is_anomaly') == True or result.get('failure_type') != "None":
            st.error(f"🚨 Anomaly Detected: {result.get('failure_type')}")
            st.warning("**Context SOP Retrieved via HuggingFace:**")
            st.code(result.get('troubleshooting_sop',
                    'No SOP found.'), language="markdown")
        else:
            st.success(
                "✅ Machine Health Status: Normal Operating Parameters Verified.")

        st.markdown("---")
        st.subheader("📋 Output Engineering Report Ticket")
        st.markdown(result['final_report'])

        # NEW PERSISTENCE BONUS: Display historical state lookback logging
        st.markdown("---")
        st.subheader("🕰️ Graph Memory State Persistence History")

        # Fetch states from the memory saver using the current thread configuration
        state_history = list(app.get_state_history(config))
        st.write(
            f"This specific asset thread tracking log has recorded **{len(state_history)}** total operational evaluation cycles.")

        with st.expander("Inspect Historical State Stack"):
            for idx, state_snapshot in enumerate(state_history):
                st.write(f"**Step {len(state_history) - idx} Log Snapshot:**")
                st.json(state_snapshot.values)
    else:
        st.info("Change values on the dashboard adjustments sliders panel and press the execution controller to trace agent logs.")
