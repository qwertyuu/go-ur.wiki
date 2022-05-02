Welcome to the mad go-ur wiki!

I had lots of fun and many years of thinking before coming up with this repo/code/concept

Note that I did not really use techniques that are recommended by data scientists, I just went with what I had in my head.

There are other ways to come up with simpler and maybe better-playing AIs (Q learning or simply min-max algorithms to name a few). I just wanted to have a go with NEAT and have fun coding it in go!

# Basic function of the AI

How does it "work"?

If I can explode the concept here, this is what it does, when there are many options for a dice throw:

- Take current board state
- For each possible pawn moves, do:
  - Play the move on an imaginary board with the same state as the current game
  - Given the current board state and the imaginary played pawn state, create a vector (see Vectorization encoding section of the wiki for more details)
  - Give the vector to the AI for it to score
- Once all possible moves are scored, pick the highest-scored move and play it for real

For the learning process, you want to do this alongside checking whether that scoring algorithm leads to wins or losses and react accordingly. More details about this in the README.

One caveat (or advantage) of this process is that the AI does not get to know what it thinks about other pawns it can play when scoring a potential board state. This means that the AI must be able to judge in an absolute manner any (and every) board state in order to be remotely good at the game. Since the game contains a (relatively) low amount of possible board states, this works. But in practice, for other games for example, I think this would be bad. I have really no idea how I could make the AI know about a dynamic number of pawn positions without RNNs and even less so try to decode what to think about its outputs (how to decode dynamic outputs from an RNN?)

Another path to make the AI better would be to iterate more than one move into the imaginary board and get some kind of tree traversal to get which of the moves leads to victories. But anyways, this is for better 🧠 than mine :)

# Position encoding

How does the code base, the board states and the AI interact with each other in a comprehensive manner? They encode, that's what they do!

## Vectorization encoding

This is a visualization of the vectorization that takes place in between a dice roll and the AI.
The numbers in the top left of the squares indicate the current board positions, and the numbers in the bottom right indicate the potential board state.

The numbers themselves span from 2 to 55 which may seem unusual. If you take a look at `data\urstartgenes.yml`, it may explain a little. The way NEAT works, it is different than with "traditional" neural networks because there is no bias matrix to keep around. Only a bias "node" which has a constant value of 1. That is useful so your AI can either use it to make some useful calculations like a bias, or leave it unused. This is why my numbers start at 2, because in the NEAT library I used, the BIAS node has an ID of 1 and the IDs start at 1. But since the vectors themselves start at 0, you would need to subtract 2 of any of the encoded numbers in order to get the index of the features in the vectors.

![ur go neat](https://user-images.githubusercontent.com/3145639/166179510-3c72f08e-994b-4887-ad50-4adec3544650.png)

As we can see, the bot always "sees" the game as if it played on the left side. Therefore, its path is [11, 8, 5, 2...] for the current board positions.

Definition of features:

- All squares - 1 means AI's pawn, -1 means enemy's pawn and 0 means empty square (no pawns)
- `my pawn in play` - a floating point number, 0 to 1, indicating the ratio of pawns in play. 0 means no pawns in play, 1 means all pawns in play
- `my pawn queue` - a floating point number, 0 to 1, indicating the ratio of pawns waiting to be played. 0 means no pawns in queue, 1 means no pawns to play
- `my pawn out` - a floating point number, 0 to 1, indicating the ratio of pawns that are out. 0 means no pawns out, 1 means all pawns out (y-y-y-you win!)
- `enemy pawn in play` - a floating point number, 0 to 1, indicating the ratio of pawns in play for the enemy of the AI. 0 means no pawns in play, 1 means all pawns in play
- `enemy pawn queue` - a floating point number, 0 to 1, indicating the ratio of pawns waiting to be played for the enemy of the AI. 0 means no pawns in queue, 1 means no pawns to play
- `enemy pawn out` - a floating point number, 0 to 1, indicating the ratio of pawns that are out for the enemy of the AI. 0 means no pawns out, 1 means all pawns out (y-y-y-you lose!)
- `winner` - -1 means enemy wins, 1 means AI wins, 0 means no winner (yet)
- `turn` - -1 means enemy's turn, 1 means AI's turn

## Player's path encoding

![ur go neat player path](https://user-images.githubusercontent.com/3145639/166182051-a73a6754-6888-45f5-a172-6bdb21f83e36.png)

When the code needs to simulate the game in memory, it often uses this encoding to keep track of where pawns are placed on the board. Instead of using absolute positions of all board positions, it uses this representation to help with moving the pawns. This is very useful to calculate where the pawn will land if moved 1, 2, 3 or 4 squares. A neat property of this representation is that, since the game of Ur is mirrored, the zone where pawns can fight has the same values for both sides.

## Inference encoding

See README for more details about this encoding.