"""
Custom Tool-Calling Agent Module

This module demonstrates how to build an AI Agent from scratch. 
Instead of relying on LangChain's "magic" prebuilt agents (like `create_react_agent`), 
we write the exact 'while' loop that enables an LLM to "think, call a tool, and read the result."
This teaches the true foundation of agentic workflows.
"""

# IMPORT EXPLANATION: langchain_google_genai
# The interface to communicate with Google's Gemini LLMs.
from langchain_google_genai import ChatGoogleGenerativeAI

# IMPORT EXPLANATION: Local tools
# These are the specific Playwright web-browsing capabilities we wrote in browser_tools.py.
from browser_tools import navigate_and_read, click_element_by_text, fill_dynamic_form, process_search_query

class SimpleAgentExecutor:
    """
    A custom implementation of a Tool-Calling loop.
    
    EDUCATIONAL NOTE: What is an Agent?
    An LLM on its own is just a text-prediction engine. But, if we:
    1. Tell the LLM what python functions (tools) it has.
    2. Read its response to see if it *asked* to use a function.
    3. Run the python function on our machine.
    4. Send the result *back* to the LLM.
    ... we create a loop that allows the LLM to interact with the real world!
    That loop is an "Agent".
    """
    def __init__(self, llm, tools, system_prompt, max_iterations=10):
        # `bind_tools` is a crucial LangChain feature. It converts our python functions
        # into JSON Schemas and passes them to the Gemini API behind the scenes.
        # This teaches the LLM *how* it can interact with our system.
        self.llm = llm.bind_tools(tools)
        
        # We create a dictionary (hash map) of our tools by name, so when the LLM
        # says "Call DuckDuckGo", we can instantly find the correct python function.
        self.tools = {tool.name: tool for tool in tools}
        
        self.system_prompt = system_prompt
        # max_iterations prevents infinite loops if the LLM gets confused.
        self.max_iterations = max_iterations
        
    def invoke(self, inputs):
        """
        The core engine loop that executes the agent's logic.
        """
        # We initialize the conversation with the System instructions and the User's command.
        messages = [
            ("system", self.system_prompt),
            ("human", inputs["input"])
        ]
        
        # The loop runs until the LLM gives a final answer or we hit the maximum iterations.
        for iteration in range(self.max_iterations):
            print(f"\n[Agent Thinking... (Iteration {iteration+1})]")
            
            # Step 1: Query the LLM
            response = self.llm.invoke(messages)
            
            # Step 2: Save the LLM's raw response to our running history
            messages.append(response)
            
            # Step 3: Check for Tool Calls
            # If `response.tool_calls` is empty, it means the LLM believes it has finished
            # the job and is just speaking to the user. We break the loop and return.
            if not response.tool_calls:
                return {"output": response.content}
                
            # Step 4: Execute Tools
            # The LLM asked us to run one or more tools.
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"] # Important for threading messages properly
                
                print(f"--> Calling Tool: `{tool_name}` with arguments: {tool_args}")
                
                # Fetch the python function from our dictionary
                tool = self.tools.get(tool_name)
                
                try:
                    # Actually execute it locally on our machine
                    tool_result = tool.invoke(tool_args)
                except Exception as e:
                    tool_result = f"Tool execution failed: {e}"
                    print(f"    Error: {e}")
                    
                # Step 5: Return Results to LLM
                # We format the result properly so the LLM knows it is the direct answer 
                # to the specific tool request it just made.
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_id, # Matches the ID the LLM generated
                    "name": tool_name,
                    "content": str(tool_result)[:10000] # Truncate to prevent context window explosion
                })
        
        return {"output": "Agent stopped: reached maximum iterations without finishing."}

def create_browser_agent():
    """
    Factory function that initializes the agent with the necessary personality and tools.
    """
    
    # Initialize the LLM model.
    # We use a low temperature (0.1) because we want the agent to be logical,
    # precise, and predictable when choosing to click buttons and write code.
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.1
    )
    
    # We provide a list of the custom tools we wrote.
    tools = [
        process_search_query,
        navigate_and_read,
        click_element_by_text,
        fill_dynamic_form
    ]
    
    # The system prompt acts as the brain and safety guardrails of the agent.
    # It explicitly coaches the LLM on which tool to use in which situation.
    system_prompt = """You are a capable 'AI Operator', a real-world browser automation agent.
    Your objective is to accomplish the user's task by browsing the real web, extracting data, 
    and filling forms dynamically.
    
    Rules:
    - If you are asked to look up something you don't know, use `duckduckgo_search` or `process_search_query` to find a URL.
    - NEVER invent a URL if you aren't sure. Search for it first.
    - To read a page, use `navigate_and_read`. It works against client-side JS websites because it uses Playwright.
    - If you need to click a button to load more context or accept a cookie modal, use `click_element_by_text`.
    - If you need to fill out a website form, use `fill_dynamic_form`. Provide the fields exactly as they appear visually on screen.
    
    If you've completed the task based on the retrieved information, give the user the final output. Always summarize what real actions you deliberately took.
    """
    
    return SimpleAgentExecutor(llm, tools, system_prompt)
