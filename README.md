# Federated learning for approximate robust MPC under privacy preservation
Under revision for Journal of Process Control
## How to use/Evaluate the results
a) Install the necessary dependencies:

```pip install -r requirements.txt```

b) Structural overview: The first case study to the CSTR can be replicated with the code found in the folder cstr, the multi-enegy system case study in the folder microgrid.

c) Run CSTR case study:
Run the main.py file. Make sure to have all of the train flags set to true. The results are stored in the ```results``` dict.

```python main.py```

d) Run Multi-energy system case study:
Run the main.py file. Make sure to have all of the train flags set to true. The results are stored in the ```results``` dict.

```python main.py```


