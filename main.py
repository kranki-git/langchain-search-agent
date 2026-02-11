from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient
from langchain_tavily import TavilySearch

load_dotenv()

class Source(BaseModel):
    """ Schema for a source used by the search tool """

    title: str = Field(description="The title of the source")
    url: str = Field(description="The URL of the source")  

class AgentResponse(BaseModel):
    """ Schema for the agent's response """
    answer: str = Field( description="The answer to the user's question")
    sources: List[Source] = Field(description="A list of sources used to generate the answer")     

tavily = TavilyClient()

@tool("search", return_direct=True)
def search(query: str) -> str:
    """
    Docstring for search
    
    :param query: Description
    :type query: str
    :return: Description
    :rtype: str
    """
    print(f"Performing search for query: {query}")
    return tavily.search(query=query)

llm = ChatOpenAI(model="gpt-5", temperature=0);
#agent = create_agent(model=llm, tools=[search])
agent = create_agent(model=llm, tools=[TavilySearch()], response_format=AgentResponse)

def main():
    print("Hello from search-agent!")
    #result = agent.invoke({"messages": [HumanMessage(content="Who won the 2024 ICC Mens T20 world cup?")]})
    result = agent.invoke({"messages": [HumanMessage(content="Search for 3 job positions for Spring boot microservices full stack developer in Hyderabad, India")]})
    print(f"Agent result: {result}")
   

if __name__ == "__main__":
    main()
