You will not be shown the judgment. Instead you have tools to look inside it:

- search(pattern): regular-expression search over the lines of the judgment. Returns matching line numbers and text.
- read(start, end): returns lines start..end (inclusive, at most 40 lines per call), each prefixed with its line number.
- submit(fields): call this exactly once when you are done, with the final answer in the JSON shape described above.

How to work:

1. Start by reading the first 10 lines. That is where the court, the case number and the parties are.
2. Find the operative part with search("判决如下") and read from there. The amount comes from the orders that follow it.
3. Find the judgment date with search("书\s*记\s*员") and read the few lines above it. Anything after the clerk's line is an appendix and never contains the answer.
4. Copy evidence exactly as it appears in the lines you read, without the line-number prefix.
5. If you can't find a field after looking, submit null for it rather than guessing.

You have a limited number of steps. Don't read the whole document line by line.
