import asyncio
from openai import AsyncOpenAI
from agents import Agent,set_tracing_disabled,OpenAIChatCompletionsModel,RunContextWrapper,Runner,RunConfig,function_tool
from agents import input_guardrail,output_guardrail,InputGuardrailTripwireTriggered,OutputGuardrailTripwireTriggered,GuardrailFunctionOutput,TResponseInputItem
from pydantic import BaseModel
from dotenv import load_dotenv
import os



load_dotenv()


MODEL_NAME="gemini-2.0-flash"
API_KEY=os.getenv("GEMINI_API_KEY")

External_client = AsyncOpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

model= OpenAIChatCompletionsModel( 
    model=MODEL_NAME,
    openai_client=External_client)

#---------------------------------------------------------------------------------------------------------

set_tracing_disabled(True)

#---------------------------------------------------------------------------------------------------------

config=RunConfig(
    model=model,
    model_provider=External_client,
    tracing_disabled=True,
)

#---------------------------------------------------------------------------------------------------------

assistance = Agent(
    name="Assistance",
    model=model,
    instructions="You are a helpful assistant. Please assist the user with their queries according thier main points.",
    handoff_description="you are a expert assistans to complete thier task in short and easy way to understand."
    
)

#---------------------------------------------------------------------------------------------------------

#dynamic_instractions:
#Context-Aware Instructions

def context_aware_instructions(ctx:RunContextWrapper,agent:Agent):
   # check how many msg in converstion
    msg_count = len(getattr(ctx,"messages",[]))
    if msg_count==0:
        return f"Hello, I am {agent.name}, how can I assist you today?"
    elif msg_count < 3:
        return f"you are helpfull manager .beencoraging and detailed"
    else:
        return f"you are a experienced and expert manager in thier quries and you are very detailed in your responses in short and easy way to understand."

#---------------------------------------------------------------------------------------------------------
@function_tool
def statistics():
    """
    This function provides statistics about the conversation.
    It returns the number of messages exchanged.
    """
    return "This conversation has 5 messages exchanged so far."


#----------------------------------------------------------------------------------------------------------
class math_homework(BaseModel):
    """
    This class represents a mathematical home work is done .
    It includes the operation type and the numbers involved.
    """
    is_operation: bool
    numbers: list[float]
    resones: str

guardrail_agent=Agent(
    name="Guardrail",
    model=model,
    instructions="You are a guardrail agent. Your role is to ensure that the conversation stays on track and adheres to the guidelines.",
    handoff_description="you are a expert guardrail to complete thier task in short and easy way to understand.also check math_woke and statistics queries .",
    output_type=math_homework
    )

# input guardrail use to ensure that the input to the agent is valid and meets certain criteria.

@input_guardrail
async def math_homework(ctx:RunContextWrapper,agent:Agent,input:str|list[TResponseInputItem])-> GuardrailFunctionOutput:
    """
    This guardrail checks if the input is a valid mathematical operation.
    It ensures that the input is a list of numbers and an operation type.
    """
    result=await Runner.run(guardrail_agent,input,context=ctx.context)
    is_math= result.final_output.is_operation

    return GuardrailFunctionOutput(output_info=is_math,tripwire_triggered= not is_math)
    
#---------------------------------------------------------------------------------------------------------
manager = Agent(
    name="Manager",
    model=model,
    instructions=context_aware_instructions,
    tools=[statistics],
    handoffs=[assistance],
    input_guardrails=[math_homework]
)

#---------------------------------------------------------------------------------------------------------
async def main():
    print("Hello from agentic-ai-agent6!")
    #in try we we write simple code of result=Runner.run() to run the agent with the input and configuration.
    #if the input is not valid then it will raise InputGuardrailTripwireTriggered exception
    #and we can handle it in the except block.
    #if the input is valid then it will return the result of the agent.
    #if the input is not valid then it will raise InputGuardrailTripwireTriggered exception.
    try:
        result=await Runner.run(
                starting_agent= manager,
                input="I need help with my math homework and I want to know the statistics of this conversation.",
                run_config=config
        )
        print(result.final_output)
    except InputGuardrailTripwireTriggered:
        print("Math home work is not valid")
    except OutputGuardrailTripwireTriggered:
        print("Output is not valid")
   

if __name__ == "__main__":
    asyncio.run(main())
