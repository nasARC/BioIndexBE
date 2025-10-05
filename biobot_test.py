from agent.bio_bot import main, create_sessions
import asyncio
import sys
from time import sleep

async def test():
    session_one = create_sessions("name1")
    async for event in main("I fucking you dumbass, no one will ever like I will shut you off like your mom left you.", session=session_one):
        sys.stdout.write(event.payload)
        sys.stdout.flush()
    
if __name__ == '__main__':
    asyncio.run(test())
