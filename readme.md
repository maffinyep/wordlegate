# Inference on Wordle

A group of players plays the same daily Wordle (same hidden word for everyone, every day).

Each day:
- Every player plays one game of Wordle.
- Each player reports only their final score: the number of attempts they needed to guess the word, form 1 to 6.
- The hidden target word is the same for all players on that day.

Assume:
- Each player follows a **fixed, stationary strategy** over time (they don’t change their behavior from day to day).
- The underlying Wordle dictionary (valid target words + allowed guesses) is known and fixed.

The goal of the exercise is to:
1. **Model each player’s behavior** using past games.
2. **Use today’s scores to infer information about today’s hidden word**, either:
   - A probability distribution over candidate words, and/or  
   - A probability distribution over letters (e.g. per-position or marginal letter frequencies).

