import streamlit as st
from datetime import datetime
import boto3
import json

st.set_page_config(page_title="AI Symptom Checker", layout="centered")
# --- Internal condition library ---
condition_library = {
    "Eczema": {
        "symptoms": ["itchy", "rash", "dry skin", "redness"],
        "severity": "mild"
    },
    "Flu": {
        "symptoms": ["fever", "chills", "sore throat", "cough", "body aches"],
        "severity": "moderate"
    },
    "Heart Attack": {
        "symptoms": ["chest pain", "shortness of breath", "nausea", "lightheadedness"],
        "severity": "emergency"
    },
    "Bronchitis": {
        "symptoms": ["persistent cough", "mucus", "chest tightness", "fatigue"],
        "severity": "moderate"
    },
    "Strep Throat": {
        "symptoms": ["sore throat", "fever", "swollen lymph nodes", "headache"],
        "severity": "moderate"
    },
    "Migraine": {
        "symptoms": ["headache", "nausea", "light sensitivity", "blurred vision"],
        "severity": "mild"
    },
    "Food Poisoning": {
        "symptoms": ["nausea", "vomiting", "diarrhea", "stomach cramps"],
        "severity": "moderate"
    }
}

# --- Initialize session history ---
if "history" not in st.session_state:
    st.session_state["history"] = []
page = st.sidebar.radio("Navigation", ["Symptom Checker", "Search History"])

# --- Matching and Prompt Logic ---
#we pass in the raw string input from user, the dictionary of conditions, and the top matches to return
def match_condition(user_input, library, top_n=3):
    matches = []
    user_input = user_input.lower()

    #loop through each conditions and extract symptom list
    #count how many symptoms of each condition matches with user input 
    for condition, info in library.items():
        symptoms = info["symptoms"]
        severity = info["severity"]
        count = sum(1 for symptom in symptoms if symptom in user_input)

        #store the conditions when match is found in matches list
        if count > 0:
            matches.append({
                "condition": condition,
                "match_count": count,
                "severity": severity
            })

    #sort all matched conditions in descending order, and return top n results
    sorted_matches = sorted(matches, key=lambda x: x["match_count"], reverse=True)
    return sorted_matches[:top_n]

#we pass in the user input and the result from match_condition, which are the top 3 matches
def create_prompt(symptom_text, condition_matches):
    if not condition_matches:
        return (
            f"User reports the following symptoms:\n\"{symptom_text}\"\n\n"
            "There were no strong matches in the condition database. "
            "Ask the user for more detail and provide general advice."
        )

    #format the matched conditions (e.g "- Flu (2 symtpoms, severity: Moderate)")
    condition_lines = "\n".join([
        f"- {c['condition']} ({c['match_count']} symptom{'s' if c['match_count'] > 1 else ''}, severity: {c['severity']})"
        for c in condition_matches
    ])

    return (
        f"User reports the following symptoms:\n\"{symptom_text}\"\n\n"
        f"Based on the symptoms, the possible conditions are:\n{condition_lines}\n\n"
        f"Please explain each condition briefly, rate its seriousness, and recommend next steps (home care, doctor visit, or emergency care). If needed, ask the user for more information."
    )

#create the client and clarify the API request, and retrieve the response
def call_claude(prompt):
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    model_id = "anthropic.claude-3-haiku-20240307-v1:0"

    body = {
        "messages": [{"role": "user", "content": prompt}],
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "temperature": 0.3,
        "top_p": 0.9
    }

    response = client.invoke_model(
        modelId=model_id,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    response_body = json.loads(response["body"].read())
    return response_body["content"][0]["text"]

# --- Streamlit UI ---
if page == "Symptom Checker":
    st.title("AI Symptom Checker")
    st.write("Describe your symptoms, and an AI will suggest possible conditions and advice.")

    user_symptoms = st.text_area("Your symptoms", placeholder="e.g. sore throat, fever, body aches")

    if st.button("Submit"):
        if user_symptoms.strip():
            with st.spinner("Working on it..."):
                top_matches = match_condition(user_symptoms, condition_library)
                prompt = create_prompt(user_symptoms, top_matches)
                ai_response = call_claude(prompt)

            # Store in session history (structured JSON)
            st.session_state.history.append({
                "timestamp": datetime.now().isoformat(),
                "symptoms": user_symptoms,
                "matches": top_matches,
                "ai_response": ai_response
            })

            st.subheader("AI Response")
            st.markdown(ai_response)

            st.subheader("Was this helpful?")
            feedback = st.radio("Your feedback", ["Yes", "No", "Somewhat"], horizontal=True)
            if feedback:
                st.success("Thank you for your feedback!")
        else:
            st.warning("Please enter your symptoms before clicking 'Submit'.")
elif page == "Search History":
    st.title("Search History")

    history = st.session_state.get("history", [])

    if history:
        for i, entry in enumerate(reversed(history), 1):
            st.markdown(f"**{i}.** *{entry['timestamp']}*")
            st.write(f"Symptoms: `{entry['symptoms']}`")

            st.write("Condition Matches:")
            for match in entry["matches"]:
                st.markdown(
                    f"- **{match['condition']}** ({match['match_count']} symptom{'s' if match['match_count'] > 1 else ''}, severity: {match['severity']})"
                )

            st.write("AI Response:")
            st.markdown(entry["ai_response"])
            st.markdown("---")
    else:
        st.info("No search history found.")
