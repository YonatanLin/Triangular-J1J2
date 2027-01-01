import subprocess
import sys
from pathlib import Path
import argparse
import math


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--" + "rtype", type=str, required=True)
    parser.add_argument("--" + "cs_path", type=str, required=True)
    parser.add_argument("--" + "chi", type=int, required=True)
    parser.add_argument("--" + "area", type=int, required=True)
    parser.add_argument("--" + "finite", type=str, required=True)
    # gutzwiller only: the projection method and its sector bond dimension (Main.ResolveSectorChiMax)
    parser.add_argument("--" + "gutz_method", type=str, default="temfpy")
    parser.add_argument("--" + "sector_chi", type=str, default="None")
    return parser


def update_and_submit_condor(script_path: str, new_memory: str):
    path = Path(script_path)

    if not path.is_file():
        print(f"Error: File '{script_path}' does not exist.")
        sys.exit(1)

    # Read the original lines
    try:
        lines = path.read_text().splitlines()
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)

    # Modify or add the RequestMemory line
    memory_line_found = False
    updated_lines = []
    new_memory_line = f"RequestMemory = {new_memory}"

    for line in lines:
        # Match case-insensitive 'request_memory'
        match = "RequestMemory" in line
        if match and not memory_line_found:
            updated_lines.append(new_memory_line)
            memory_line_found = True
        elif not match:
            updated_lines.append(line)

    # If request_memory wasn't in the file, append it before the queue line
    if not memory_line_found:
        print("RequestMemory not found in script. Appending it.")
        # Try to insert before the 'queue' command if it exists
        queue_index = next(
            (
                i
                for i, l in enumerate(updated_lines)
                if l.strip().lower().startswith("queue")
            ),
            None,
        )
        if queue_index is not None:
            updated_lines.insert(queue_index, new_memory_line)
        else:
            updated_lines.append(new_memory_line)

    # Write the updates back to the file
    try:
        path.write_text("\n".join(updated_lines) + "\n")
        print(f"Successfully updated memory requirement to {new_memory}.")
    except Exception as e:
        print(f"Error writing to file: {e}")
        sys.exit(1)

    # Execute condor_submit
    print(f"Submitting {script_path} via condor_submit...")
    try:
        result = subprocess.run(
            ["condor_submit", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        print("Submission successful!")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print("Error during condor_submit:")
        print(e.stderr)
        sys.exit(e.returncode)


def dmrgMem(params_dict):
    chi, finite, area = params_dict["chi"], params_dict["finite"], params_dict["area"]
    chi_factor = 2e-7 * chi**2
    if finite=="finite":
        chi_factor *= 0.8
    mem_req = chi_factor * area * 1024
    return round(mem_req)

def gutzwillerMem(params_dict):
    # GB per chi^2 * area, from the peaks of the finished runs (condor samples MemoryUsage only every few minutes, so
    # the true peak can be higher; 15e-9 got infinite runs held on memory):
    # infinite: 1.4e-8 - 2.9e-8 (YC5-9, chi 3000-25000), growing with chi: 3.2e-8, 11% above the largest. chi is the
    #           number of states kept: kept_chi (Gutzwiller.SlateriMPSKeptChi) when svd_min keeps less than chi
    # finite: 0.45e-8 - 0.77e-8 (YC6, Lx 10-18, chi 8000-15000): 1e-8, 30% above the largest
    # all of these had real tensors: twice that for complex ones (the chiral spin liquid). Measured locally (YC6, the same
    # Dirac state real and cast to complex, less the 0.2-0.4 GB of the imports): infinite, chi 2000: 1.1 GB and 2.4 GB (the
    # chiral spin liquid 2.2 GB); finite, Lx 6: the chi^2 part twice as large. No large complex run was measured
    # the copy of the projected state that the infinite runs keep to check the canonical form (iMPSCanonicalForm.CheckSameState)
    # is not in the peak, which is before the projection ends, with the Slater state (4 times the memory of the projected one).
    # Measured locally with and without it (YC6, chi 2000, one virtual parity and "both"; YC5, chi 2000 and YC4, chi 4000, "both"): the same
    # peak to 3 MB of 1.2 - 3.9 GB. The check itself reaches 0.38 of the peak for one parity, 0.52 - 0.96 for "both"
    chi, area = params_dict["chi"],  params_dict["area"]
    if params_dict.get("gutz_method", "temfpy") == "factorized":
        return factorizedGutzwillerMem(params_dict)
    if params_dict["finite"] == "finite":
        chi_factor = 1e-8 * chi**2
    else:
        chi_factor = 3.2e-8 * min(chi, params_dict.get("kept_chi") or chi)**2
    if params_dict.get("complex", False):
        chi_factor *= 2
    return ((chi_factor * area) + 1) * 1024


def factorizedGutzwillerMem(params_dict):
    # the factorized projection (Gutzwiller.FactorizedGutzwillerProjection / ...Infinite) is dominated by its three
    # layer environments, chi * chi0^2 per site; 1.6e-8 GB per site * chi * chi0^2 is them dense and complex (16 bytes)
    # on all sites. The peaks of the finished infinite runs (YC5-9, chi 1024-3500, chi0 500-2500) are 2.5e-9 - 3.6e-9:
    # 4.2e-9, 16% above the largest. No finite run was measured: the dense bound. chi0 default as
    # Main.ResolveSectorChiMax.
    chi, area, finite = params_dict["chi"], params_dict["area"], params_dict["finite"] == "finite"
    sector_chi = params_dict.get("sector_chi", "None")
    if sector_chi in (None, "None"):
        chi0 = math.ceil(math.sqrt(chi)) if finite else math.ceil(chi / 2)
    else:
        chi0 = int(sector_chi)
    return round((((1.6e-8 if finite else 4.2e-9) * area * chi * chi0**2) + 1) * 1024)


if __name__ == "__main__":
    args = build_parser().parse_args()
    args_dict = vars(args)
    print(f"args dict: {args_dict}")

    sub_path = args_dict["cs_path"]
    run_type = args_dict["rtype"]
    
    req_mem = 1

    if run_type == "dmrg":
        req_mem = dmrgMem(args_dict)
    elif run_type == "gutzwiller":
        req_mem = gutzwillerMem(args_dict)
    else:
        print("Illegal run type")
        exit(1)

    update_and_submit_condor(sub_path, req_mem)
