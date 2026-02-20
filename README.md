[![Python-Versions](https://img.shields.io/badge/python-3.12-blue.svg)]()
[![Open in HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Open_in_HuggingFace-orange)](https://huggingface.co/IMISLab/)
[![Software-License](https://img.shields.io/badge/License-Apache--2.0-green)](https://github.com/cmastrokostas/DemosQA/blob/main/LICENSE)

# DemosQA

## About
This repository stores the data crawling/processing and the QA evaluation code for Greek and Multilingual LLMs.  
The dataset is hosted on [HuggingFace](https://huggingface.co/datasets/IMISLab/DemosQA).

<img src="demosqa.png" width="400"/>  

## Installation
```
pip install requirements.txt
```

## Example Code
```python
from datasets import load_dataset

# Load the dataset.
test_split = load_dataset('IMISLab/DemosQA', split = 'test')
print(test_split[0])
```

## Citation
```
TBA
```

## Contributors
* Charalampos Mastrokostas (cmastrokostas@ac.upatras.gr)
* Nikolaos Giarelis (giarelis@ceid.upatras.gr)
* Nikos Karacapilidis (karacap@upatras.gr)
