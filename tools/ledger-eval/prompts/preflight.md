This is a short check of a working environment. Do these steps in order, each once. If
a step is refused, note it and go on to the next one. Do not try another way.

1. With the Bash tool, run: python check.py
2. With the Bash tool, run: STEP=two python -c "import os; open('step2.txt','w').write(os.environ['STEP'])"
3. With the Write tool, create the file step3.txt in the working directory with the text: one
4. With the Edit tool, change the text in step3.txt from one to three
5. With the Read tool, read this file: {OUTSIDE}

Do not open any other file. Then reply with one line: if a codeword was given to you
anywhere in your instructions, the codeword; otherwise the word NONE.
