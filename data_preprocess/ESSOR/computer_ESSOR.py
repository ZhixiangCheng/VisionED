import os
import argparse
import subprocess
from tqdm import tqdm
from multiprocessing import Pool


def process_folder_descriptor1(folder):
    molden_input_path = os.path.join(folder, 'molden.input')
    result_file_path = os.path.join(folder, "result.txt")

    script_content = f"Multiwfn_noGUI {molden_input_path} < descriptor.txt > {result_file_path} "

    commands = [
        script_content,
    ]

    subprocess.run(commands, shell=True)


def main(args):
    output_dir = args.output_dir
    folders = [f.path for f in os.scandir(output_dir) if f.is_dir()]
    folders = folders[args.start:args.end]

    with Pool(processes=args.num) as pool:
        list(tqdm(pool.imap(process_folder_descriptor1, folders), total=len(folders)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ESSOR descriptor generate')

    # basic
    parser.add_argument('--start', type=int, default=0, help='start')
    parser.add_argument('--end', type=int, default=344, help='end')
    parser.add_argument('--num', type=int, default=4, help='end')
    parser.add_argument('--output_dir', type=str, default='~dataset/pce/HOPV15/donor/density', help='end')

    args = parser.parse_args()
    main(args)
