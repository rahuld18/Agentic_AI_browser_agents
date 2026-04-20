"""
Browser Agent Main Entry Point

This file serves as the entry point for the AI Operator project. 
It loads the environment variables, initializes our custom agent, and runs 
a continuous command-line loop so the user can issue instructions to the agent.
"""

# IMPORT EXPLANATION: dotenv and os
# We use python-dotenv to securely load our GEMINI_API_KEY from a local .env file.
# The 'os' module allows us to interact with those environment variables.
from dotenv import load_dotenv
import os

# IMPORT EXPLANATION: Local imports
# We import our custom assembly function from `agent.py`.
from agent import create_browser_agent
# We import the `cleanup` function from `browser_tools.py` to ensure the Playwright
# browser closes gracefully when the program exits.
from browser_tools import cleanup

def main():
    """
    Main execution loop for the browser operator.
    """
    # 1. Load the environment configuration
    load_dotenv()
    
    # 2. Validation check: Ensure the key exists
    if not os.environ.get("GEMINI_API_KEY"):
         print("Error: GEMINI_API_KEY environment variable is not set in .env")
         return

    # 3. Print the welcoming UI
    print("=========================================")
    print("      AI Operator - Real World Agent     ")
    print("=========================================\n")
    print("I can browse the web using Playwright and Google's Gemini.\n")
    print("Example 1: 'Go to Hacker News, extract the top 3 story headlines.'")
    print("Example 2: 'Search for Github on duckduckgo, go to their page, and click Sign Up.'")
    
    # 4. Initialize our custom agent (see agent.py for details)
    agent = create_browser_agent()
    
    # 5. Start the interactive loop
    try:
        while True:
            print("\nEnter your instruction (paste as many lines as you want).")
            print("To submit, press Enter on an empty line (or type 'quit' to exit):")
            
            # This nested loop allows users to paste multi-line instructions
            # without triggering submission on the first newline.
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
                
            # Connect the lines into a single string
            instruction = "\n".join(lines).strip()
            
            if not instruction:
                continue
                
            # Check if user wants to exit
            if instruction.lower() in ['quit', 'exit', 'q']:
                break
                
            print("\n[Executing] Please wait...\n")
            
            # 6. Invoke the Agent
            # Like most LangChain setups, we invoke the agent by passing a dictionary
            # containing the input.
            try:
                response = agent.invoke({"input": instruction})
                
                # The agent returns a dictionary with the key "output"
                print("\n==== FINAL ANSWER ====\n")
                print(response.get("output", "No output returned."))
                print("\n======================\n")
            except Exception as e:
                 print(f"An error occurred executing the task: {e}")
                 
    finally:
        # 7. Cleanup
        # If the user presses Ctrl+C or quits, the `finally` block ensures
        # we don't leave phantom headless Chromium browsers running in the background.
        cleanup()
        print("Goodbye!")

if __name__ == "__main__":
    main()
