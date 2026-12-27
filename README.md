# Crimson Clash Discord Bot App

> [!WARNING]
> If you are not a Crimson member, hush this is not for you :P

This bot should make things easier to organize the guild clashes all the members have to do is go to the selected discord channel send thier images main stats, extended stats, visages, insights and buddy (optionally equipment) and type /clash discord will make them autofill the rounds so for example you want to use your MC for round 1,2 you'll send your MC images then do /clash 1,2 the bot will warn that you need to fill out the remaining 2 rounds (same way as before but with different character) then once automatically the bot detects you submited the 4 rounds it will paste the csv format in the output channel (usually visible only to co-leaders and guild leaders) [TODO GOOGLE SHEET API]

How to test:
```clone the repo```
```python -m venv venv```
```\venv\Scripts\activate``` or on Linux ```source /venv/bin/activate``` (not so sure about linux rn I'm windows peasant)
```pip install -r requiremnts.txt```
```python ocr.py```

That's it also the repo has the bot script and some tools like ```normalize.py``` this formattes the image to the same size the app does internally (good for templates and other tests) and ```roi_tool.py``` this tool allows you to choose anchor point and fields you want the OCR to read simply select first the anchor (read the terminal for controls) after the first selection select the fields you want to read then go back to terminal and type in the name of the field (you can also now do multi-line still scuffed but you can do name:2 this will divide the field into 2 lines and read those)
