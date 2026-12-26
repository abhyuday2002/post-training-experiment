"""160 everyday questions. The first 48 after a fixed shuffle are for testing only."""
import random

HOW = """boil an egg|clean a cast iron pan|remove a coffee stain from a shirt|fall asleep faster|save money on groceries|train for a 5k run|keep a houseplant alive|write a cover letter|prepare for a job interview|fix a squeaky door
unclog a sink|make pancakes from scratch|start a vegetable garden|learn to play the guitar|stop biting my nails|pack a suitcase efficiently|sharpen a kitchen knife|improve my posture|remember people's names|organize my closet
make friends in a new city|ask for a raise|clean my laptop keyboard|cook rice without burning it|get rid of fruit flies|take better photos with my phone|start a daily journal|wash a wool sweater|teach a dog to sit|make my home warmer in winter
choose a good mattress|read more books|speed up my old computer|get over a bad day|make iced coffee at home|hang a picture frame straight|remove candle wax from a table|learn basic Spanish|plan a birthday party|reduce screen time
keep avocados from turning brown|iron a dress shirt|change a flat bicycle tire|write a thank you note|make a simple budget|calm down before a speech|freeze fresh herbs|get better at chess|descale a kettle|wake up earlier
store onions and potatoes|stretch after a workout|clean a microwave|pick a ripe watermelon|make a paper airplane|deal with a noisy neighbor|sew on a button|improve my handwriting|brew loose leaf tea|protect my skin from the sun
study for a math exam|split chores with a roommate|get dog hair off a couch|set up a home office|roast vegetables|write a short poem|keep my bathroom from getting moldy|start meditating|choose running shoes|pack a healthy lunch
back up my photos|politely decline an invitation|make soup less salty|clean white sneakers|find a new hobby|keep cut flowers fresh|learn to swim as an adult|bake bread without a machine|remember to drink water|repot a plant""".replace("\n", "|").split("|")

WHY = """Why is the sky blue?|Why do cats purr?|Why does bread rise?|Why do leaves change color in autumn?|Why do we dream?|Why is the ocean salty?|Why do onions make you cry?|Why do we yawn?|Why does ice float?|Why do bees make honey?
Why does the moon change shape?|Why do dogs wag their tails?|Why is exercise good for you?|Why do we have seasons?|Why does metal feel cold?|Why do birds migrate?|Why does popcorn pop?|Why do people get hiccups?|Why is sleep important?|Why do stars twinkle?
What causes thunder?|What is compost used for?|What is the difference between jam and jelly?|What makes a good leader?|What is a credit score?|What is inflation?|What does a heat pump do?|What is the best way to learn a language?|What is a healthy breakfast?|What makes a story interesting?
What is the difference between a crocodile and an alligator?|What is a mortgage?|What does yeast do?|What are the benefits of walking?|What is a good gift for a teacher?|What should I bring on a camping trip?|What is the point of stretching?|What is a rainbow?|What causes jet lag?|What is a good first pet?
How do airplanes fly?|How does a microwave oven work?|How do vaccines work?|How does recycling work?|How do fish breathe?|How does Wi-Fi work?|How do magnets work?|How does a camera work?|How do plants make food?|How does soap clean things?
How long does it take to learn to drive?|How much water should I drink a day?|How often should I water a cactus?|How long do goldfish live?|How often should I change my sheets?|How much sleep do teenagers need?|How do bridges stay up?|How does a refrigerator work?|How do volcanoes form?|How long can cooked rice stay in the fridge?
Is it cheaper to cook or eat out?|Is coffee bad for you?|Should I learn to code?|Should I rent or buy a home?|Is it safe to eat raw cookie dough?|Can plants grow without sunlight?|Can you eat apple seeds?|Is it better to walk or run?|Should I charge my phone overnight?|Can cats see in the dark?
Should I stretch before running?|Is dark chocolate healthy?|Can you microwave foil?|Is a dishwasher better than washing by hand?|Should I buy a used car?|Can dogs eat bananas?|Is tap water safe to drink?|Can you freeze milk?|Should I take notes by hand?|Is it worth getting travel insurance?""".replace("\n", "|").split("|")

QUESTIONS = [f"How do I {x}?" for x in HOW] + WHY
random.Random(1234).shuffle(QUESTIONS)
TEST, POOL = QUESTIONS[:48], QUESTIONS[48:]
