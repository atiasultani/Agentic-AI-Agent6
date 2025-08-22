import asyncio
from openai import AsyncOpenAI
from agents import (
    Agent, set_tracing_disabled, OpenAIChatCompletionsModel,
    RunContextWrapper, Runner, RunConfig, function_tool,
    input_guardrail, output_guardrail,
    InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered,
    GuardrailFunctionOutput, TResponseInputItem
)
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# ---------------------------------------------------------------------------------------------------------
# ENV SETUP
load_dotenv()

MODEL_NAME = "gemini-2.0-flash"
API_KEY = os.getenv("GEMINI_API_KEY")

External_client = AsyncOpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model=MODEL_NAME,
    openai_client=External_client
)

set_tracing_disabled(True)

config = RunConfig(
    model=model,
    model_provider=External_client,
    tracing_disabled=True,
)

# ---------------------------------------------------------------------------------------------------------
# BASE AGENTS

assistance = Agent(
    name="Assistance",
    model=model,
    instructions="You are a helpful assistant. Only answer math or statistics questions.",
    handoff_description="Expert assistant for math/statistics queries."
)

def context_aware_instructions(ctx: RunContextWrapper, agent: Agent):
    msg_count = len(getattr(ctx, "messages", []))
    if msg_count == 0:
        return f"Hello, I am {agent.name}, I can only help with math and statistics."
    elif msg_count < 3:
        return f"You are a helpful manager. Only allow math/statistics queries."
    else:
        return f"You are an expert manager. Only allow math/statistics queries, give short and clear answers."

@function_tool
def statistics():
    """Return dummy conversation statistics"""
    return "This conversation has 5 messages exchanged so far."

# ---------------------------------------------------------------------------------------------------------
# INPUT GUARDRAIL

class MathInputCheck(BaseModel):
    is_math_or_stat: bool
    reason: str

guardrail_agent_in = Agent(
    name="InputGuardrail",
    model=model,
    instructions="Check if the user input is math/statistics related. Respond with is_math_or_stat=True/False.",
    output_type=MathInputCheck
)

@input_guardrail
async def math_input_guardrail(
    ctx: RunContextWrapper,
    agent: Agent,
    input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent_in, input, context=ctx.context)
    is_valid = result.final_output.is_math_or_stat

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not is_valid
    )

# ---------------------------------------------------------------------------------------------------------
# OUTPUT GUARDRAIL

class MathOutputCheck(BaseModel):
    is_math_or_stat: bool
    reason: str

guardrail_agent_out = Agent(
    name="OutputGuardrail",
    model=model,
    instructions="Check if the assistant output is math/statistics related. Respond with is_math_or_stat=True/False.",
    output_type=MathOutputCheck
)

@output_guardrail
async def math_output_guardrail(
    ctx: RunContextWrapper,
    agent: Agent,
    output: str | BaseModel
) -> GuardrailFunctionOutput:
    text_out = output if isinstance(output, str) else str(output)
    result = await Runner.run(guardrail_agent_out, text_out, context=ctx.context)
    is_valid = result.final_output.is_math_or_stat

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not is_valid
    )

# ---------------------------------------------------------------------------------------------------------
# MANAGER AGENT

manager = Agent(
    name="Manager",
    model=model,
    instructions=context_aware_instructions,
    tools=[statistics],
    handoffs=[assistance],
    input_guardrails=[math_input_guardrail],
    output_guardrails=[math_output_guardrail],
)

# ---------------------------------------------------------------------------------------------------------
# MAIN

async def main():
    print("Hello from agentic-ai-agent6!")
    msg=input("Enter your message: ")
    try:
        result = await Runner.run(
            starting_agent=manager,
            input=msg,
            run_config=config
        )
        print("FINAL ANSWER:", result.final_output)
    except InputGuardrailTripwireTriggered:
        print("❌ Input blocked: Only math/statistics queries are allowed.")
    except OutputGuardrailTripwireTriggered:
        print("❌ Output blocked: Response was not math/statistics related.")

if __name__ == "__main__":
    asyncio.run(main())
