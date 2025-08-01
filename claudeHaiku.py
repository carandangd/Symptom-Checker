import boto3
import json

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
    }
}

def match_condition(user_input, library, top_n=3):
    matches = []
    user_input = user_input.lower()

    for condition, info in library.items():
        symptoms = info["symptoms"]
        severity = info["severity"]
        count = sum(1 for symptom in symptoms if symptom in user_input)

        if count > 0:
            matches.append({
                "condition": condition,
                "match_count": count,
                "severity": severity
            })

    # we produce a list of tuples and sort by the number of matched symptoms
    sorted_matches = sorted(matches, key=lambda x: x["match_count"], reverse=True)
    return sorted_matches[:top_n]

def create_prompt(symptom_text, condition_matches):
    condition_lines = "\n".join([
        f"- {c['condition']} ({c['match_count']} symptom{'s' if c['match_count'] > 1 else ''}, severity: {c['severity']})"
        for c in condition_matches
    ])
    
    return (
        f"The user reports these symptoms:\n\"{symptom_text}\"\n\n"
        f"Here are the top matched conditions based on symptom similarity:\n{condition_lines}\n\n"
        f"Please:\n"
        f"1. Briefly explain each condition.\n"
        f"2. Clarify how serious it might be based on the severity level.\n"
        f"3. Recommend appropriate next steps (e.g., home care, seeing a doctor, or emergency care).\n\n"
        f"Then, kindly ask the user:\n"
        f"– if they'd like to provide more details (e.g., duration, triggers, or additional symptoms),\n"
        f"– and whether this information was helpful to them (yes/no).\n"
        f"Format the response clearly and conversationally."
    )


def call_claude(prompt):
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    model_id = "anthropic.claude-3-haiku-20240307-v1:0"

    body = {
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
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
    return response_body["content"]

if __name__ == "__main__":
    user_input = "I've been running a higher fever and my throat feels irritated when I swallow."

    top_matches = match_condition(user_input, condition_library)
    prompt = create_prompt(user_input, top_matches)
    
    print("=== Claude Prompt ===")
    print(prompt)
    print("\n=== Claude Response ===")
    response = call_claude(prompt)
    print(response)
    feedback = input("\nWas this information helpful? (yes/no): ").strip().lower()

    if feedback == "no":
        more_info = input("Would you like to provide more details about your symptoms? (yes/no): ").strip().lower()
        if more_info == "yes":
            additional_input = input("Please enter any new or more specific symptoms: ")
            user_input += " " + additional_input  # Append to the original input
            top_matches = match_condition(user_input, condition_library)
            prompt = create_prompt(user_input, top_matches)
            
            print("\n=== Updated Claude Prompt ===")
            print(prompt)
            print("\n=== Updated Claude Response ===")
            response = call_claude(prompt)
            print(response)
        else:
            print("Thanks for your feedback. Take care!")
    else:
        print("Glad to hear that! Let me know if you have more questions.")