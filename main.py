from src.crawl import *
from src.process import *
from src.experiments import *
from src.dataset_analysis import *

def main():

    # DemosQA dataset creation.
    process_greekreddit()
    greece_crawl()
    create_csv_dataset()

    # Greek QA datasets processing.
    process_truthful_qa()
    process_medical_mcqa_greek()
    process_belebele_el()
    process_mcqa_greek_asep()
    process_include()

    # Greek QA datasets analysis and experiments.
    analyze()
    run_mc_experiments()

    return

if __name__ == '__main__': main()
