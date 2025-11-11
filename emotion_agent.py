"""
Emotion-Aware AI Chatbot with Real-Time Streaming
Complete implementation using LangChain, LangGraph, and Ollama
"""

from typing import Literal
import sys
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# ============================================================================
# STEP 1: Define Emotion Handling Tools
# ============================================================================

@tool
def handle_happy_emotion(user_message: str) -> str:
    """
    Handle happy, positive, joyful, or excited emotions.
    Use this when the user expresses happiness, satisfaction, or positive feelings.
    
    Args:
        user_message: The user's message expressing happiness
        
    Returns:
        An encouraging and positive response
    """
    import random
    responses = [
        "I'm glad to hear you're feeling positive! 😊 Would you like to share more about what's making you happy?",
        "That's wonderful! How can I help you make the most of this positive energy?",
        "Awesome! What would you like to explore or accomplish today?",
        "Great to hear! Your enthusiasm is contagious! What's next on your mind?"
    ]
    return random.choice(responses)


@tool
def handle_sad_emotion(user_message: str) -> str:
    """
    Handle sad, disappointed, melancholic, or negative emotions.
    Use this when the user expresses sadness, disappointment, or feeling down.
    
    Args:
        user_message: The user's message expressing sadness
        
    Returns:
        An empathetic and supportive response
    """
    import random
    responses = [
        "I understand you might be going through a difficult time. 💙 Would you like to talk about what's troubling you?",
        "I'm here to listen. Sometimes sharing helps. What's on your mind?",
        "I'm here to support you. How can I help you feel better?",
        "That sounds tough. Remember, it's okay to feel this way. What can I do to help?"
    ]
    return random.choice(responses)


@tool
def handle_angry_emotion(user_message: str) -> str:
    """
    Handle angry, frustrated, hostile, or irritated emotions.
    Use this when the user expresses anger, frustration, or aggressive feelings.
    
    Args:
        user_message: The user's message expressing anger
        
    Returns:
        A calming and understanding response
    """
    import random
    responses = [
        "I can sense some frustration in your message. 😤 Would you like to tell me what happened?",
        "I understand you're upset. Let's work through this together. What's causing your frustration?",
        "I'm here to help. What can I do to address your concerns?",
        "That sounds frustrating. Let me help you find a solution. What's the main issue?"
    ]
    return random.choice(responses)


@tool
def handle_curious_emotion(user_message: str) -> str:
    """
    Handle curious, inquisitive, questioning, or knowledge-seeking emotions.
    Use this when the user asks questions or expresses interest to learn more.
    
    Args:
        user_message: The user's message expressing curiosity
        
    Returns:
        An engaging response that encourages exploration
    """
    import random
    responses = [
        "I love your curiosity! 🤔 What specifically would you like to know more about?",
        "That's a great question! Let me help you explore this topic. What aspect interests you most?",
        "Let's dive deeper! What would you like to discover?",
        "Interesting question! I'm excited to explore this with you. Where should we start?"
    ]
    return random.choice(responses)


# ============================================================================
# STEP 2: Create Tools List and Bind to LLM
# ============================================================================

emotion_tools = [
    handle_happy_emotion,
    handle_sad_emotion,
    handle_angry_emotion,
    handle_curious_emotion
]

# Initialize LLM with tool binding
llm = ChatOllama(model="llama3.2:3b", temperature=0)
llm_with_tools = llm.bind_tools(emotion_tools)


# ============================================================================
# STEP 3: Define Graph Nodes
# ============================================================================

def call_model(state: MessagesState):
    """
    Agent node that invokes LLM with bound tools.
    The LLM decides which emotion tool to call based on the user's message.
    """
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def execute_tools(state: MessagesState):
    """
    Execute the tools that the LLM decided to call.
    """
    tool_node = ToolNode(emotion_tools)
    return tool_node.invoke(state)


# ============================================================================
# STEP 4: Define Routing Logic
# ============================================================================

def should_continue(state: MessagesState) -> Literal["tools", "end"]:
    """
    Conditional edge function that routes based on whether tools were called.
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # If LLM called tools, execute them
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "tools"
    # Otherwise, end the workflow
    return "end"


# ============================================================================
# STEP 5: Build the Graph
# ============================================================================

def create_emotion_agent():
    """
    Create an agentic emotion router using LangGraph.
    """
    workflow = StateGraph(MessagesState)
    
    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", execute_tools)
    
    # Set entry point
    workflow.set_entry_point("agent")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END
        }
    )
    
    # After tool execution, return to agent for final response
    workflow.add_edge("tools", "agent")
    
    return workflow.compile()


# ============================================================================
# STEP 6: Streaming Chat Interface
# ============================================================================

def print_stream(chunk: str):
    """Helper function to print streaming text"""
    print(chunk, end="", flush=True)


def run_streaming_chat():
    """
    Main function to run the interactive streaming chatbot.
    """
    # Create the emotion agent
    emotion_agent = create_emotion_agent()
    
    # Initialize chat history
    chat_history = []
    
    # Welcome message
    print("="*70)
    print("🤖 Emotion-Aware AI Assistant (Real-Time Streaming)")
    print("="*70)
    print("I can detect your emotions and respond accordingly!")
    print("\nCommands:")
    print("  • Type 'quit', 'exit', or 'q' to end conversation")
    print("  • Type 'history' to see conversation history")
    print("  • Type 'clear' to clear conversation history")
    print("="*70)
    
    # Interactive loop
    while True:
        # Get user input
        user_input = input("\n💬 You: ").strip()
        
        # Handle exit commands
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye! Take care!")
            break
        
        # Handle history command
        if user_input.lower() == 'history':
            if not chat_history:
                print("📜 No conversation history yet.")
                continue
            print("\n📜 Conversation History:")
            print("-" * 70)
            for i, msg in enumerate(chat_history):
                role = "You" if isinstance(msg, HumanMessage) else "AI"
                content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                print(f"{i+1}. [{role}]: {content}")
            print("-" * 70)
            continue
        
        # Handle clear command
        if user_input.lower() == 'clear':
            chat_history = []
            print("🗑️  Conversation history cleared!")
            continue
        
        # Skip empty input
        if not user_input:
            continue
        
        # Add user message to history
        user_msg = HumanMessage(content=user_input)
        chat_history.append(user_msg)
        
        try:
            print("\n🤖 AI: ", end="", flush=True)
            
            # Track if we've started printing the final response
            final_response_started = False
            tool_called = False
            full_response = ""
            
            # Stream the graph execution
            for event in emotion_agent.stream(
                {"messages": chat_history},
                stream_mode="values"
            ):
                # Get messages from the event
                messages = event.get('messages', [])
                
                if not messages:
                    continue
                
                last_message = messages[-1]
                
                # Check if tool was called
                if isinstance(last_message, AIMessage) and hasattr(last_message, 'tool_calls'):
                    if last_message.tool_calls and not tool_called:
                        tool_name = last_message.tool_calls[0]['name']
                        emotion = tool_name.replace('handle_', '').replace('_emotion', '')
                        print(f"[Detected: {emotion}] ", end="", flush=True)
                        tool_called = True
                
                # Print the final AI response
                if isinstance(last_message, AIMessage) and last_message.content:
                    if not final_response_started:
                        final_response_started = True
                    
                    # Print only new content
                    if len(last_message.content) > len(full_response):
                        new_content = last_message.content[len(full_response):]
                        print_stream(new_content)
                        full_response = last_message.content
            
            print()  # New line after response
            
            # Add the final AI response to history
            if messages and isinstance(messages[-1], AIMessage):
                chat_history.append(messages[-1])
                
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
            chat_history.pop()  # Remove user message if interrupted
            continue
            
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            chat_history.pop()  # Remove user message on error
            continue


# ============================================================================
# STEP 7: Alternative Streaming Mode (Token-by-Token)
# ============================================================================

def run_streaming_chat_with_tokens():
    """
    Alternative version with true token-by-token streaming.
    Uses stream_mode="messages" for real-time token output.
    """
    emotion_agent = create_emotion_agent()
    chat_history = []
    
    print("="*70)
    print("🤖 Emotion-Aware AI Assistant (Token Streaming)")
    print("="*70)
    print("Type 'quit' to exit\n")
    
    while True:
        user_input = input("\n💬 You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not user_input:
            continue
        
        chat_history.append(HumanMessage(content=user_input))
        
        try:
            print("\n🤖 AI: ", end="", flush=True)
            
            # Stream with messages mode for token-level output
            for chunk, metadata in emotion_agent.stream(
                {"messages": chat_history},
                stream_mode="messages"
            ):
                # Only print content from agent node
                if metadata.get('langgraph_node') == 'agent':
                    if hasattr(chunk, 'content') and chunk.content:
                        print_stream(chunk.content)
            
            print()  # New line
            
            # Get final state to update history
            final_state = emotion_agent.invoke({"messages": chat_history})
            chat_history = final_state['messages']
            
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            chat_history.pop()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("\nSelect streaming mode:")
    print("1. Standard streaming (recommended)")
    print("2. Token-by-token streaming (experimental)")
    
    choice = input("\nEnter choice (1 or 2, default=1): ").strip()
    
    if choice == "2":
        run_streaming_chat_with_tokens()
    else:
        run_streaming_chat()
