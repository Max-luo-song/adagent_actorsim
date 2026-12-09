"""Minimal replacement-model adapter example; does not execute a driving model."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sensor_packets import load_frame, to_model_input

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt',help='optional_sensors/<frame>/receipt.json')
    parser.add_argument('--coordinates',choices=['sensor','ego','world'],default='ego')
    parser.add_argument('--source-frame',type=int)
    parser.add_argument('--generation')
    args=parser.parse_args()
    value=to_model_input(load_frame(args.receipt),coordinates=args.coordinates,
                         expected_source_frame=args.source_frame,expected_generation=args.generation)
    print({key:(list(v.shape) if key=='points' else v) for key,v in value.items()})

if __name__=='__main__':main()
