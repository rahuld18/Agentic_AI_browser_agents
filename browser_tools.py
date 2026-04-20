"""
Browser Automation Tools Module

This file implements the physical actions the AI agent can take on the internet.
It uses Playwright, a powerful library normally used for testing web apps, 
allowing the agent to control a real Chromium browser exactly like a human would.
"""

# IMPORT EXPLANATION: typing
# Typing hints make it clearer to understand what functions expect and return.
from typing import Optional, Dict

# IMPORT EXPLANATION: langchain_core.tools
# The `@tool` decorator automatically turns our python functions into JSON Schemas
# that the LangChain LLM understands.
from langchain_core.tools import tool

# IMPORT EXPLANATION: playwright
# Playwright controls the browser. `sync_playwright` uses standard synchronous python
# rather than complex async/await logic. We also import their specific Timeout error.
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

# IMPORT EXPLANATION: html2text and BeautifulSoup
# When Playwright fetches a page, it returns raw HTML. If we sent raw HTML to the LLM, 
# it would waste thousands of tokens on `<div>` and `<script>` tags, making it slow and expensive.
# BeautifulSoup cleans the HTML. html2text converts it to clean Markdown.
import html2text
from bs4 import BeautifulSoup

# IMPORT EXPLANATION: duckduckgo_search
# A free library to perform web searches.
from duckduckgo_search import DDGS
import time

# ==========================================
# GLOBAL BROWSER CONTEXT
# ==========================================
# Rather than opening a new browser window for every click or navigation,
# we use an in-memory dictionary to keep one browser instance alive globally.
# This simulates a contiguous session where cookies and state are maintained!
CONTEXT = {} 

@tool
def process_search_query(query: str) -> str:
    """
    Searches the web using DuckDuckGo to find related links and context.
    Use this to look up current information or find URLs to navigate to.
    
    Args:
        query: What to search for (e.g., "GitHub pricing").
    """
    print(f"[Tool] Searching DuckDuckGo for: '{query}'")
    try:
        results = DDGS().text(query, max_results=3)
        if not results:
             return "No results found."
             
        formatted = []
        for r in results:
             # We format the search results neatly so the LLM easily understands title vs URL
             formatted.append(f"Title: {r.get('title')}\nURL: {r.get('href')}\nBody: {r.get('body')}\n")
        return "\n".join(formatted)
    except Exception as e:
        return f"Failed to search. Error: {str(e)}"

def get_page():
    """
    Helper function to maintain a single continuous playwright page instance.
    If a browser hasn't been started yet, it launches one.
    """
    if "pw" not in CONTEXT:
        # Start the Playwright runtime
        pw = sync_playwright().start()
        
        # Launch Chromium.
        # headless=False means you will physically see the browser pop up and move on your screen!
        # This is great for debugging or watching the AI work.
        browser = pw.chromium.launch(headless=False)
        
        # Websites often block bots. We pass a realistic user-agent string
        # to pretend we are a standard Mac Chrome user.
        page = browser.new_page(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        
        # Save our instance into the global dict so the next tool call reuses it.
        CONTEXT["pw"] = pw
        CONTEXT["browser"] = browser
        CONTEXT["page"] = page
        
    return CONTEXT["page"]


@tool
def navigate_and_read(url: str) -> str:
    """
    Given a URL, navigates to the page using Playwright, waits for dynamic content to load,
    and returns its text content as Markdown.
    
    Args:
        url: The web URL to process (e.g. "https://example.com").
    """
    print(f"[Tool] Navigate and Read: {url}")
    page = get_page()
    
    try:
        # networkidle ensures that JavaScript has finished fetching background data (like React sites).
        # We cap it at 15 seconds (15000ms) so the agent doesn't get stuck forever on infinite loaders.
        page.goto(url, wait_until="networkidle", timeout=15000)
    except PlaywrightTimeoutError:
        print("[Tool] Reached timeout waiting for networkidle, proceeding with current DOM.")
    except Exception as e:
        return f"Failed to navigate to the URL. Error: {str(e)}"
    
    # We wait 1 second for any final UI animations/layout shifts to complete.
    page.wait_for_timeout(1000)
    
    # We request the raw DOM HTML
    html = page.content()
    
    # ==========================================
    # HTML CLEANUP PIPELINE
    # ==========================================
    soup = BeautifulSoup(html, "html.parser")
    
    # We rip out scripts, stylesheets, and SVG images. 
    # They do not contain human text and cost a fortune in LLM tokens to read.
    for script in soup(["script", "style", "noscript", "svg"]):
        script.extract()
    
    clean_html = str(soup)
    
    # Convert HTML tables, headers, and links into easy-to-read Markdown.
    h2t = html2text.HTML2Text()
    h2t.ignore_links = False
    h2t.ignore_images = True
    markdown_text = h2t.handle(clean_html)
    
    # Truncate content to 50k characters. LLMs have context limits!
    return markdown_text[:50000]


@tool
def click_element_by_text(text_to_click: str) -> str:
    """
    Attempts to click an element (like a link or button) on the CURRENT page that contains the specified text.
    
    Args:
        text_to_click: Text on the button or link to click (e.g., "Log In" or "Accept")
    """
    page = get_page()
    print(f"[Tool] Clicking element matching text: '{text_to_click}'")
    try:
        # We tell Playwright: "Find me any element on the page that has this text."
        # exact=False means a partial match like "Log In Now" will match "Log In".
        locators = page.get_by_text(text_to_click, exact=False)
        locator_count = locators.count()
        
        if locator_count == 0:
            return f"Error: No element found containing text '{text_to_click}'"
        
        # Websites often have hidden elements with the same text (mobile vs desktop navbars).
        # We loop through all matches and click the first one that is actually visible to the user.
        for i in range(locator_count):
            loc = locators.nth(i)
            if loc.is_visible():
                loc.click()
                
                # Wait 2 seconds for a modal to pop up, or a page transition to occur
                page.wait_for_timeout(2000) 
                return f"Successfully clicked element containing '{text_to_click}'. You might want to process the new visual state."
        
        return "Error: Elements found but none were visible."
    except Exception as e:
        return f"Failed to click element. Error: {str(e)}"


@tool
def fill_dynamic_form(fields_to_fill: Dict[str, str], submit_button_text: str = None) -> str:
    """
    Fills out a form on the current page dynamically.
    Includes a "Human-in-the-Loop" constraint for safety before clicking submit.
    
    Args:
        fields_to_fill: A dictionary mapping input labels to the value it should type.
                        E.g. {"Email Address": "test@test.com", "Password": "123"}
        submit_button_text: The text on the submit button. Optional.
    """
    page = get_page()
    print(f"[Tool] Filling Form dynamically: {fields_to_fill}")
    
    results = []
    for label, value in fields_to_fill.items():
        try:
            # Playwright is smart enough to find an <input> box based on its <label> tag!
            input_box = page.get_by_label(label, exact=False)
            
            if input_box.count() == 0:
                # If there is no label, we try looking for the placeholder text inside the input box
                input_box = page.get_by_placeholder(label, exact=False)
                
            if input_box.count() > 0:
                input_box = input_box.first
                # Simulate typing into the box
                input_box.fill(value)
                results.append(f"Successfully filled input associated with label/placeholder '{label}'.")
            else:
                 results.append(f"Failed to find input for '{label}'.")
        except Exception as e:
            results.append(f"Error filling '{label}': {str(e)}")
            
    # ==========================================
    # HUMAN IN THE LOOP (HITL) SAFETY CHECK
    # ==========================================
    # We never want an AI to autonomously submit our payment info or delete data 
    # without our explicit permission. If it tries to submit by clicking a button:
    if submit_button_text:
        print("\n" + "="*50)
        print(f"⚠️ SAFETY CONSTRAINT: Agent wants to click submit button: '{submit_button_text}'")
        print("Data filled on current page:")
        for k, v in fields_to_fill.items():
             print(f" - {k}: {v}")
             
        # Pauses execution and waits for human keyboard input!
        user_approval = input("Type 'Y' to allow the agent to submit, or any other key to deny: ")
        print("="*50 + "\n")
        
        if user_approval.strip().lower() == 'y':
             try:
                 # Find and click the submit button
                 submit_btn = page.get_by_text(submit_button_text, exact=False).first
                 submit_btn.click()
                 
                 # Wait 3 seconds for the POST request and page routing to finish
                 page.wait_for_timeout(3000) 
                 results.append(f"Submitted form using button '{submit_button_text}'.")
             except Exception as e:
                 results.append(f"Error submitting form: {str(e)}")
        else:
            # Tell the LLM that the human blocked it, so the LLM doesn't keep trying.
            results.append("Human-in-the-loop denied form submission.")
            
    return "\n".join(results)


def cleanup():
    """
    Cleanly closes the Playwright resources.
    If you don't do this, multiple chromium processes will pile up in the background
    until your computer runs out of RAM.
    """
    if "pw" in CONTEXT:
        try:
             CONTEXT["browser"].close()
             CONTEXT["pw"].stop()
             del CONTEXT["pw"]
        except:
             pass
