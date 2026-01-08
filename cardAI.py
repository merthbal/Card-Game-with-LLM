from flask import Flask, request, jsonify
from crewai import Agent, Task, Crew, Process
import os

app = Flask(__name__)

# Configuration
os.environ["OPENAI_API_BASE"] = 'https://api.groq.com/openai/v1'
os.environ["OPENAI_MODEL_NAME"] = 'llama3-70b-8192'
os.environ["OPENAI_API_KEY"] = ''

is_verbose = True

cardMaster = Agent(
    role="Card Dealer",
    goal="Deal the cards to the player",
    backstory="You are an AI assistant whose only job is to deal the cards to the player without any tricks.",
    verbose=is_verbose,
    allow_delegation=False
)

ruleAssistant = Agent(
    role="Rule Assistant",
    goal="Explains the rules of the game to the player",
    backstory="You are an AI assistant whose only job is to explain the rules and give tips to the player without any tricks.",
    verbose=is_verbose,
    allow_delegation=False
)

deal_cards_task = Task(
    description=f"Deal cards to four players equally.",
    agent=cardMaster,
    expected_output="52 cards are dealt to the players equally."
)

rule_explain_task = Task(
    description=f"Explains the rules to each player",
    agent=ruleAssistant,
    expected_output="Rules of the game is explained briefly to the player if he/she wants."
)

@app.route('/kickoff', methods=['GET'])
def kickoff():
    crew = Crew(
        agents=[cardMaster, ruleAssistant],
        tasks=[deal_cards_task, rule_explain_task],
        verbose=True,
        process=Process.sequential
    )
    output = crew.kickoff()
    return jsonify(output)

if __name__ == '__main__':
    app.run(debug=True)
    #from waitress import serve
    #serve(app, host="127.0.0.1", port=5000)
