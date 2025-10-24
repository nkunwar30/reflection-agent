from typing import TypedDict, Annotated
from dotenv import load_dotenv
from chain import generate_chain, reflect_chain
import os

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessageGraph):
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageGraph):
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}


builder = StateGraph(state_schema=MessageGraph)
builder.add_node(REFLECT, reflection_node)
builder.add_node(GENERATE, generation_node)
builder.set_entry_point(GENERATE)


def should_continue(state: MessageGraph):
    if len(state["messages"]) > 6:
        return END
    return REFLECT


builder.add_conditional_edges(
    GENERATE, should_continue, path_map={END: END, REFLECT: REFLECT}
)

builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
# mermaid = graph.get_graph().draw_mermaid()
# with open("TestGraph.mmd", "w", encoding="utf-8") as f:
#    f.write(mermaid)
# graph.get_graph().draw_png("TestGraph.png")
graph.get_graph().print_ascii()

if __name__ == "__main__":
    print("Hello, LangGraph")
    inputs = HumanMessage(
        content="""Make this tweet better:"
                          Hi EFPO team , could you care to respond whether 
                          Joint Declaration issue resolved yet or not? I am still getting "Invalid OTP" 
                          issue while submitting the pertinenet documents towards Joint Declarations updates.."""
    )
    response = graph.invoke(inputs)
