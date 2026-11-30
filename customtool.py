from langchain.tools import tool

# CREATING THE TOOL BY WRAPPING UP THE FUNC WITH @TOOL

@tool
def get_greeting(name : str):


    return f"Hello {name} , How are you?"

# TOOL CREATED 