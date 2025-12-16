from langchain_core.tools import tool
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os 

load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation",
    max_new_tokens=150,
    do_sample=True,
    temperature=0.5,
)

model = ChatHuggingFace(llm = llm)

WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

if not WEATHERSTACK_API_KEY:
        raise ValueError("The weatherstack api key is missing")

@tool
def weather_tool(city : str) -> dict:
        """
        Fetches current weather information for a given city using the Weatherstack API.
        """
        params = {
                    "access_key" : WEATHERSTACK_API_KEY,
                    "query" : city
                }
        url = requests.get("http://api.weatherstack.com/current", params=params)
        response = url.json()
        return response

@tool
def news_tool(info : str) -> str:
        """
        It fetches the current news for the given topic.
        """
        search = DuckDuckGoSearchRun()
        response = search.run(info)
        return response

tools = {
        "search" : news_tool,
        "weather" : weather_tool
}

prompt = """
You are a ReAct agent.

You MUST follow this EXACT format.
Do NOT add quotes.
Do NOT combine fields.

Correct example:
Action: search
Action Input: pollution in New Delhi

Available tools:
search
weather

Format:
Thought:
Action:
Action Input:
Observation:
Final Answer:

Question: {input}

"""

def reactagent(question, max_steps=5):
    scratchpad = ""

    for step in range(1, max_steps + 1):
        print(f"\n{'='*20}")
        print(f"STEP {step}")
        print(f"{'='*20}")

        full_prompt = prompt.format(input=question) + scratchpad

        print("\n--- PROMPT SENT TO LLM ---")
        print(full_prompt)

        response = model.invoke(full_prompt).content

        print("\n--- RAW LLM RESPONSE ---")
        print(response)

        if "Final Answer" in response:
            print("\n✅ FINAL ANSWER FOUND")
            return response

        try:
            action_line = response.split("Action:")[1].split("\n")[0].strip()
            action = action_line.split()[0]

            action_input = response.split("Action Input:")[1].split("\n")[0].strip()

            if action_input.lower() == "none":
                action_input = question

        except IndexError:
            print("❌ Failed to parse LLM output")
            return "Parsing error"


        print("\n--- PARSED VALUES ---")
        print("Action      :", action)
        print("Action Input:", action_input)

        if action not in tools:
            print("❌ Unknown tool requested")
            return f"Unknown tool: {action}"

        print("\n--- TOOL EXECUTION ---")
        if action == "weather":
            observation = tools[action].invoke({"city": action_input})
        else:
            observation = tools[action].invoke({"info": action_input})

        print("Observation:")
        print(observation)

        scratchpad += f"\nObservation: {observation}\n"

    return "⛔ Stopped after max steps"



print(reactagent("what is the current news on pollution in New Delhi, then find the current temperature of New Delhi"))




        







