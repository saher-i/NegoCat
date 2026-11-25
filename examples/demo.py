import asyncio

from yourmeow import MockBackend

from negocat import NegoCat


async def main() -> None:
    async with NegoCat(backend=MockBackend()) as agent:
        print((await agent.run("Help me negotiate my internet bill.")).content)
        async for event in agent.stream("Hello"):
            if event.type == "text_delta":
                print(event.delta, end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main())
