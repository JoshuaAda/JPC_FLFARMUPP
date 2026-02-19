from openfhe import *
import torch

#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import multiprocessing
import os
import uuid

import crypten

import numpy as np
import subprocess
import time

mp_spdz_dir = os.path.expanduser('../mpspdz3/mp-spdz-0.4.0')

class MultiProcessLauncher:
    # run_process_fn will be run in subprocesses.
    def __init__(self, world_size, run_process_fn, fn_args=None):
        env = os.environ.copy()
        env["WORLD_SIZE"] = str(world_size)
        multiprocessing.set_start_method("spawn")

        # Use random file so multiple jobs can be run simultaneously
        INIT_METHOD = "file:///tmp/crypten-rendezvous-{}".format(uuid.uuid1())
        env["RENDEZVOUS"] = INIT_METHOD

        self.processes = []
        for rank in range(world_size):
            process_name = "process " + str(rank)
            process = multiprocessing.Process(
                target=self.__class__._run_process,
                name=process_name,
                args=(rank, world_size, env, run_process_fn, fn_args),
            )
            self.processes.append(process)

        if crypten.mpc.ttp_required():
            ttp_process = multiprocessing.Process(
                target=self.__class__._run_process,
                name="TTP",
                args=(
                    world_size,
                    world_size,
                    env,
                    crypten.mpc.provider.TTPServer,
                    None,
                ),
            )
            self.processes.append(ttp_process)

    @classmethod
    def _run_process(cls, rank, world_size, env, run_process_fn, fn_args):
        for env_key, env_value in env.items():
            os.environ[env_key] = env_value
        os.environ["RANK"] = str(rank)
        orig_logging_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.INFO)
        crypten.init()
        logging.getLogger().setLevel(orig_logging_level)
        if fn_args is None:
            run_process_fn()
        else:
            run_process_fn(fn_args)

    def start(self):
        for process in self.processes:
            process.start()

    def join(self):
        for process in self.processes:
            process.join()
            assert (
                process.exitcode == 0
            ), f"{process.name} has non-zero exit code {process.exitcode}"

    def terminate(self):
        for process in self.processes:
            process.terminate()

def secretaverage(x):
    program="sum"
    num_parties=len(x)
    for pid in range(num_parties):
        filename = f"{mp_spdz_dir}/Player-Data/Input-P{pid}-0"
        with open(filename, "w") as f:
            for val in x[pid]:
                f.write(f"{val}\n")
    print("✅ Inputs written")
    processes = []
    for pid in range(num_parties):
        cmd = [
            f"{mp_spdz_dir}/shamir-party.x", str(pid), #semi2k-party "-T", "1",
            "-N", str(num_parties),"-T", "1",
            "-OF", "output_dir",  # output folder
            program
        ]
        print(f"Launching party {pid}: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd=mp_spdz_dir)
        processes.append(proc)
        time.sleep(0.5)  # small stagger helps prevent race conditions

    # Wait for all to complete
    for proc in processes:
        proc.wait()
    print("✅ All parties finished")

    output_file = os.path.join(mp_spdz_dir, "output_dir-P2-0")
    if not os.path.exists(output_file):
        raise FileNotFoundError(f"Output not found: {output_file}")

    with open(output_file, "r") as f:
        # Convert each line to float
        values = [float(line.strip()) for line in f if line.strip()]

    sum = np.array(values)
    print("Sum:")
    print(sum)
    return sum/num_parties


def secretsvm(X,y,rho,lamda,Ws,equal=True):
    if equal:
        rho=lamda
    program="svm"
    num_parties=len(X)
    for pid in range(num_parties):
        filename = f"{mp_spdz_dir}/Player-Data/Input-P{pid}-0"
        with open(filename, "w") as f:
            for val in X[pid]:
                f.write(str(val)[1:-1]+"\n")
            for val in y[pid]:
                f.write(str(val)[1:-1]+"\n")
            if pid==0:

                f.write(f"{rho}\n")
                f.write(f"{1/rho}\n")
                f.write(f"{lamda}\n")
                n=len(X)*X[0].shape[0]
                Id=rho*np.eye(n-1)
                Id2=np.eye(n)
                for val in Id:
                    f.write(str(val)[1:-1]+"\n")
                for val in Id2:
                    f.write(str(val)[1:-1]+"\n")
                for val in Ws[25,:,:]:
                    f.write(str(val)[1:-1]+"\n")
                # for k in range(Ws.shape[0])  :
                #     for val in Ws[k,:,:]:
                #         f.write(str(val)[1:-1] + "\n")
                zer=np.zeros((n-1,1))
                # for val in zer:
                #    f.write(str(val)[1:-1] + "\n")
                for k in range(3):
                    for val in zer:
                        f.write(str(val)[1:-1]+"\n")
                f.write(f"{0}\n")
                one=np.ones((n-1,1))

                for val in one:
                    f.write(str(val)[1:-1]+"\n")




    print("✅ Inputs written")
    processes = []
    for pid in range(num_parties):
        cmd = [
            f"{mp_spdz_dir}/shamir-party.x", str(pid),
            "-N", str(num_parties),
            "-T", "1",
            "-OF", "output_dir",  # output folder
            program
        ]
        print(f"Launching party {pid}: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd=mp_spdz_dir)
        processes.append(proc)
        time.sleep(0.5)  # small stagger helps prevent race conditions

    # Wait for all to complete
    for proc in processes:
        proc.wait()
    print("✅ All parties finished")

    output_file = os.path.join(mp_spdz_dir, "output_dir-P2-0")
    if not os.path.exists(output_file):
        raise FileNotFoundError(f"Output not found: {output_file}")

    with open(output_file, "r") as f:
        # Convert each line to float
        values = [float(line.strip()) for line in f if line.strip()]

    alphab = np.array(values)
    print("Result:")
    print(alphab)
    return alphab
def secretsvmpoly(X,y,rho,lamda,Ws,equal=True):
    if equal:
        rho=lamda
    program="svm"
    num_parties=len(X)
    for pid in range(num_parties):
        filename = f"{mp_spdz_dir}/Player-Data/Input-P{pid}-0"
        with open(filename, "w") as f:
            for val in X[pid]:
                f.write(str(val)[1:-1]+"\n")
            for val in y[pid]:
                f.write(str(val)[1:-1]+"\n")
            if pid==0:

                f.write(f"{rho}\n")
                f.write(f"{1/rho}\n")
                f.write(f"{lamda}\n")
                n=len(X)*X[0].shape[0]
                Id=rho*np.eye(n-1)
                Id2=np.eye(n)
                for val in Id:
                    f.write(str(val)[1:-1]+"\n")
                for val in Id2:
                    f.write(str(val)[1:-1]+"\n")
                for val in Ws[25,:,:]:
                    f.write(str(val)[1:-1]+"\n")
                # for k in range(Ws.shape[0])  :
                #     for val in Ws[k,:,:]:
                #         f.write(str(val)[1:-1] + "\n")
                zer=np.zeros((n-1,1))
                # for val in zer:
                #    f.write(str(val)[1:-1] + "\n")
                for k in range(3):
                    for val in zer:
                        f.write(str(val)[1:-1]+"\n")
                f.write(f"{0}\n")
                one=np.ones((n-1,1))

                for val in one:
                    f.write(str(val)[1:-1]+"\n")




    print("✅ Inputs written")
    processes = []
    for pid in range(num_parties):
        cmd = [
            f"{mp_spdz_dir}/shamir-party.x", str(pid),
            "-N", str(num_parties),
            "-T", "1",
            "-OF", "output_dir",  # output folder
            program
        ]
        print(f"Launching party {pid}: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd=mp_spdz_dir)
        processes.append(proc)
        time.sleep(0.5)  # small stagger helps prevent race conditions

    # Wait for all to complete
    for proc in processes:
        proc.wait()
    print("✅ All parties finished")

    output_file = os.path.join(mp_spdz_dir, "output_dir-P2-0")
    if not os.path.exists(output_file):
        raise FileNotFoundError(f"Output not found: {output_file}")

    with open(output_file, "r") as f:
        # Convert each line to float
        values = [float(line.strip()) for line in f if line.strip()]

    alphab = np.array(values)
    print("Result:")
    print(alphab)
    return alphab
def thresholdweightedsum(cc,pk,sks,x,w,batchSize,device):

    len_grad=len(x[0])
    num_batches=int(torch.ceil(torch.tensor(len_grad/batchSize)))
    xenc=[]
    for k in range(len(x)):
        xenck=[]
        xpad=torch.zeros(num_batches*batchSize)
        xpad[:len_grad]=x[k]
        for l in range(num_batches):
            xenck.append(cc.Encrypt(pk,cc.MakeCKKSPackedPlaintext((w[k]*xpad[l*batchSize:(l+1)*batchSize]).tolist())))
        xenc.append(xenck)
    yenc=xenc[0].copy()
    for k in range(1,len(x)):
        for l in range(num_batches):
            yenc[l]=cc.EvalAdd(yenc[l],xenc[k][l])
    ypad=torch.zeros(num_batches*batchSize,device=device)

    for l in range(num_batches):
        partials2 = []
        for k in range(len(x)-1):
            partials2.append(cc.MultipartyDecryptMain([yenc[l]], sks[k])[0])
        partials2.append(cc.MultipartyDecryptLead([yenc[l]], sks[-1])[0])




        ypad[l*batchSize:(l+1)*batchSize] = torch.tensor(cc.MultipartyDecryptFusion(partials2).GetRealPackedValue(),device=device)
    return ypad[:len_grad]

def thresholdaverage(cc,pk,sks,x,batchSize,device):

    len_grad=len(x[0])
    num_batches=int(torch.ceil(torch.tensor(len_grad/batchSize)))
    xenc=[]
    for k in range(len(x)):
        xenck=[]
        xpad=torch.zeros(num_batches*batchSize)
        xpad[:len_grad]=x[k]
        for l in range(num_batches):
            xenck.append(cc.Encrypt(pk,cc.MakeCKKSPackedPlaintext((xpad[l*batchSize:(l+1)*batchSize]).tolist())))
        xenc.append(xenck)
    yenc=xenc[0].copy()
    for k in range(1,len(x)):
        for l in range(num_batches):
            yenc[l]=cc.EvalAdd(yenc[l],xenc[k][l])
    ypad=torch.zeros(num_batches*batchSize,device=device)

    for l in range(num_batches):
        partials2 = []
        for k in range(len(x)-1):
            partials2.append(cc.MultipartyDecryptMain([yenc[l]], sks[k])[0])
        partials2.append(cc.MultipartyDecryptLead([yenc[l]], sks[-1])[0])




        ypad[l*batchSize:(l+1)*batchSize] = torch.tensor(cc.MultipartyDecryptFusion(partials2).GetRealPackedValue(),device=device)

    return ypad[:len_grad]/len(x)

def collaborativedecryption(cc,sks,N,x,device):
    partials = []
    for k in range(N - 1):
        partials.append(cc.MultipartyDecryptMain([x], sks[k])[0])
    partials.append(cc.MultipartyDecryptLead([x], sks[-1])[0])
    return torch.tensor(cc.MultipartyDecryptFusion(partials).GetRealPackedValue(), device=device)

def fheaverage(cc,pk,sks,x,batchSize,device):

    len_grad=len(x[0])
    num_batches=int(torch.ceil(torch.tensor(len_grad/batchSize)))
    xenc=[]
    for k in range(len(x)):
      xpad=torch.zeros(num_batches*batchSize)
      xpad[:len_grad]=x[k]
      xenc.append(cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext((xpad).tolist())))

        # xenck=[]
        # xpad=torch.zeros(num_batches*batchSize)
        # xpad[:len_grad]=x[k]
        # for l in range(num_batches):
        #     xenck.append(cc.Encrypt(pk,cc.MakeCKKSPackedPlaintext((xpad[l*batchSize:(l+1)*batchSize]).tolist())))
        # xenc.append(xenck)
    yenc=xenc[0].Clone()
    zeros=np.zeros(batchSize).tolist()
    yenc=cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext(zeros))
    for k in range(len(x)):
            yenc=cc.EvalAdd(yenc,xenc[k])


    ypad = torch.tensor(cc.Decrypt(sks,yenc).GetRealPackedValue(),device=device)
    return ypad[:len_grad]/len(x)


def setupFHE(batchSize=16,multDepth=1,security=True,ringDim=16):
    parameters = CCParamsCKKSRNS()

    scaleTech=FIXEDAUTO

    secretKeyDist = UNIFORM_TERNARY
    parameters.SetSecretKeyDist(secretKeyDist)
    if security:
        parameters.SetSecurityLevel(HEStd_128_classic)

    if get_native_int() == 128:
        rescale_tech = ScalingTechnique.FIXEDAUTO
        dcrt_bits = 78
        first_mod = 89
    else:
        rescale_tech = ScalingTechnique.FLEXIBLEAUTO
        dcrt_bits = 59
        first_mod = 60

    parameters.SetScalingModSize(dcrt_bits)
    parameters.SetScalingTechnique(rescale_tech)
    parameters.SetFirstModSize(first_mod)

    multiplicativeDepth = multDepth  # Adjust according to your requirements
    parameters.SetMultiplicativeDepth(multiplicativeDepth)
    #parameters.SetKeySwitchTechnique(HYBRID)


    if not security:
        batchSize = batchSize  # Adjust batch size if needed
        parameters.SetBatchSize(batchSize)
        parameters.SetRingDim(ringDim)

    #compressionLevel = COMPRESSION_LEVEL.COMPACT  # or COMPRESSION_LEVEL.SLACK
    #parameters.SetInteractiveBootCompressionLevel(compressionLevel)

    cryptoContext = GenCryptoContext(parameters)
    cryptoContext.Enable(PKE)
    cryptoContext.Enable(KEYSWITCH)
    cryptoContext.Enable(LEVELEDSHE)
    keys = cryptoContext.KeyGen()
    cryptoContext.EvalMultKeyGen(keys.secretKey)

    if security:
        ringDim = cryptoContext.GetRingDimension()
    else:
        ringDim=ringDim
    maxNumSlots = ringDim // 2

    print(f"TCKKS scheme is using ring dimension {ringDim}")
    print(f"TCKKS scheme number of slots         {batchSize}")
    print(f"TCKKS scheme max number of slots     {maxNumSlots}")
    print(f"TCKKS example with Scaling Technique {scaleTech}")


    return cryptoContext, keys

def setupThresholdFHE(N=3,batchSize=16,multDepth=1,security=True,ringDim=16):
    parameters = CCParamsCKKSRNS()

    scaleTech=FIXEDAUTO

    secretKeyDist = UNIFORM_TERNARY
    parameters.SetSecretKeyDist(secretKeyDist)
    if security:
        parameters.SetSecurityLevel(HEStd_128_classic)

    if get_native_int() == 128:
        rescale_tech = ScalingTechnique.FIXEDAUTO
        dcrt_bits = 78
        first_mod = 89
    else:
        rescale_tech = ScalingTechnique.FLEXIBLEAUTO
        dcrt_bits = 59
        first_mod = 60

    parameters.SetScalingModSize(dcrt_bits)
    parameters.SetScalingTechnique(rescale_tech)
    parameters.SetFirstModSize(first_mod)
    if not security:
        parameters.SetRingDim(ringDim)

    multiplicativeDepth = multDepth  # Adjust according to your requirements
    parameters.SetMultiplicativeDepth(multiplicativeDepth)
    parameters.SetKeySwitchTechnique(HYBRID)

    batchSize = batchSize  # Adjust batch size if needed
    parameters.SetBatchSize(batchSize)

    compressionLevel = COMPRESSION_LEVEL.COMPACT  # or COMPRESSION_LEVEL.SLACK
    parameters.SetInteractiveBootCompressionLevel(compressionLevel)

    cryptoContext = GenCryptoContext(parameters)
    cryptoContext.Enable(PKE)
    cryptoContext.Enable(KEYSWITCH)
    cryptoContext.Enable(LEVELEDSHE)
    cryptoContext.Enable(ADVANCEDSHE)
    cryptoContext.Enable(MULTIPARTY)


    maxNumSlots = ringDim // 2

    print(f"TCKKS scheme is using ring dimension {ringDim}")
    print(f"TCKKS scheme number of slots         {batchSize}")
    print(f"TCKKS scheme max number of slots     {maxNumSlots}")
    print(f"TCKKS example with Scaling Technique {scaleTech}")

    numParties = N

    print("\n===========================IntMPBoot protocol parameters===========================\n")
    print(f"number of parties: {numParties}\n")
    print("===============================================================\n")

    if N==3:
        kp1 = cryptoContext.KeyGen()
        kp2 = cryptoContext.MultipartyKeyGen(kp1.publicKey)
        kp3 = cryptoContext.MultipartyKeyGen(kp2.publicKey)

        evalMultKey = cryptoContext.KeySwitchGen(kp1.secretKey, kp1.secretKey)
        evalMultKey2 = cryptoContext.MultiKeySwitchGen(kp2.secretKey, kp2.secretKey, evalMultKey)
        evalMultKey3 = cryptoContext.MultiKeySwitchGen(kp3.secretKey, kp3.secretKey, evalMultKey)

        evalMultAB = cryptoContext.MultiAddEvalKeys(evalMultKey, evalMultKey2, kp2.publicKey.GetKeyTag())
        evalMultABC = cryptoContext.MultiAddEvalKeys(evalMultAB, evalMultKey3, kp3.publicKey.GetKeyTag())

        evalMultBAB = cryptoContext.MultiMultEvalKey(kp2.secretKey, evalMultAB, kp2.publicKey.GetKeyTag())
        evalMultAAB = cryptoContext.MultiMultEvalKey(kp1.secretKey, evalMultAB, kp2.publicKey.GetKeyTag())
        evalMultBABC = cryptoContext.MultiMultEvalKey(kp2.secretKey, evalMultABC, kp3.publicKey.GetKeyTag())
        evalMultAABC = cryptoContext.MultiMultEvalKey(kp1.secretKey, evalMultABC, kp3.publicKey.GetKeyTag())
        evalMultCABC = cryptoContext.MultiMultEvalKey(kp3.secretKey, evalMultABC, kp3.publicKey.GetKeyTag())

        evalMultFinal = cryptoContext.MultiAddEvalMultKeys(evalMultAAB, evalMultBAB, evalMultAB.GetKeyTag())
        cryptoContext.InsertEvalMultKey([evalMultFinal])
        evalMultABABC = cryptoContext.MultiAddEvalMultKeys(evalMultBABC, evalMultAABC, evalMultBABC.GetKeyTag())
        evalMultFinal2 = cryptoContext.MultiAddEvalMultKeys(evalMultABABC, evalMultCABC, evalMultCABC.GetKeyTag())
        cryptoContext.InsertEvalMultKey([evalMultFinal2])

        cryptoContext.EvalSumKeyGen(kp1.secretKey)
        evalSumKeys = cryptoContext.GetEvalSumKeyMap(kp1.secretKey.GetKeyTag())
        evalSumKeysB = cryptoContext.MultiEvalSumKeyGen(kp2.secretKey, evalSumKeys, kp2.publicKey.GetKeyTag())
        evalSumKeysC = cryptoContext.MultiEvalSumKeyGen(kp3.secretKey, evalSumKeys, kp3.publicKey.GetKeyTag())
        evalSumKeysAB = cryptoContext.MultiAddEvalSumKeys(evalSumKeys, evalSumKeysB, kp2.publicKey.GetKeyTag())
        evalSumKeysJoin = cryptoContext.MultiAddEvalSumKeys(evalSumKeysC, evalSumKeysAB, kp3.publicKey.GetKeyTag())
        cryptoContext.InsertEvalSumKey(evalSumKeysJoin)

        if not kp1.good():
            print("Key generation failed!")
            exit(1)
        if not kp2.good():
            print("Key generation failed!")
            exit(1)
        if not kp3.good():
            print("Key generation failed!")
            exit(1)
        return cryptoContext, kp3.publicKey, [kp1.secretKey, kp2.secretKey, kp3.secretKey]
    else:
        kp1 = cryptoContext.KeyGen()
        kps=[]
        kps.append(kp1)
        for k in range(N-1):
            kps.append(cryptoContext.MultipartyKeyGen(kps[k].publicKey))
        evalMultKeys=[]
        evalMultKey=cryptoContext.KeySwitchGen(kp1.secretKey, kp1.secretKey)
        evalMultKeys.append(evalMultKey)
        for k in range(N-1):
           evalMultKeys.append(cryptoContext.MultiKeySwitchGen(kps[k].secretKey, kps[k].secretKey, evalMultKey))

        kp2=kps[1]
        kp3=kps[2]

        evalMultKey2=evalMultKeys[1]
        evalMultKey3 = evalMultKeys[2]

        evalMultcombined=[]
        evalMultcombined.append(cryptoContext.MultiAddEvalKeys(evalMultKey, evalMultKeys[1], kps[1].publicKey.GetKeyTag()))
        for k in range(1,N):
            evalMultcombined.append(cryptoContext.MultiAddEvalKeys(evalMultcombined[k-1], evalMultKeys[k], kps[k].publicKey.GetKeyTag()))

        evalMultcombined2=[]
        for k in range(N):
            evalMultcombined2.append(cryptoContext.MultiMultEvalKey(kps[-k].secretKey,evalMultcombined[-1],kps[-1].publicKey.GetKeyTag()))
        evalMultcombined3=[]
        evalMultcombined3.append(cryptoContext.MultiAddEvalMultKeys(evalMultcombined2[0],evalMultcombined2[1],evalMultcombined2[0].GetKeyTag()))
        for k in range(N-2):
            evalMultcombined3.append(cryptoContext.MultiAddEvalMultKeys(evalMultcombined2[k+2],evalMultcombined2[k],evalMultcombined2[k+2].GetKeyTag()))
        evalMultFinal=cryptoContext.MultiAddEvalMultKeys(evalMultcombined2[-1],evalMultcombined3[-1],kps[-1].publicKey.GetKeyTag())
        cryptoContext.InsertEvalMultKey([evalMultFinal])
        # evalMultAB = cryptoContext.MultiAddEvalKeys(evalMultKey, evalMultKey2, kp2.publicKey.GetKeyTag())
        # evalMultABC = cryptoContext.MultiAddEvalKeys(evalMultAB, evalMultKey3, kp3.publicKey.GetKeyTag())
        #
        # evalMultBAB = cryptoContext.MultiMultEvalKey(kp2.secretKey, evalMultAB, kp2.publicKey.GetKeyTag())
        # evalMultAAB = cryptoContext.MultiMultEvalKey(kp1.secretKey, evalMultAB, kp2.publicKey.GetKeyTag())
        # evalMultBABC = cryptoContext.MultiMultEvalKey(kp2.secretKey, evalMultABC, kp3.publicKey.GetKeyTag())
        # evalMultAABC = cryptoContext.MultiMultEvalKey(kp1.secretKey, evalMultABC, kp3.publicKey.GetKeyTag())
        # evalMultCABC = cryptoContext.MultiMultEvalKey(kp3.secretKey, evalMultABC, kp3.publicKey.GetKeyTag())
        #
        # evalMultFinal = cryptoContext.MultiAddEvalMultKeys(evalMultAAB, evalMultBAB, evalMultAB.GetKeyTag())
        # cryptoContext.InsertEvalMultKey([evalMultFinal])
        # evalMultABABC = cryptoContext.MultiAddEvalMultKeys(evalMultBABC, evalMultAABC, evalMultBABC.GetKeyTag())
        # evalMultFinal2 = cryptoContext.MultiAddEvalMultKeys(evalMultABABC, evalMultCABC, evalMultCABC.GetKeyTag())
        # cryptoContext.InsertEvalMultKey([evalMultFinal2])


        cryptoContext.EvalSumKeyGen(kp1.secretKey)
        evalSumKeys = cryptoContext.GetEvalSumKeyMap(kp1.secretKey.GetKeyTag())
        evalSumKeyslist=[]
        evalSumKeyslist.append(evalSumKeys)
        for k in range(N-1):
            evalSumKeyslist.append(cryptoContext.MultiEvalSumKeyGen(kps[k].secretKey,evalSumKeys,kps[k].publicKey.GetKeyTag()))
        evalSumKeyscombinedlist=[]
        evalSumKeyscombinedlist.append(cryptoContext.MultiAddEvalSumKeys(evalSumKeys, evalSumKeyslist[1], kps[1].publicKey.GetKeyTag()))
        for k in range(N-3):
            evalSumKeyscombinedlist.append(
                cryptoContext.MultiAddEvalSumKeys(evalSumKeyslist[k+2], evalSumKeyscombinedlist[k], kps[k+2].publicKey.GetKeyTag()))

        evalSumKeysJoin=cryptoContext.MultiAddEvalSumKeys(evalSumKeyslist[N-1], evalSumKeyslist[N-3], kps[N-1].publicKey.GetKeyTag())
        cryptoContext.InsertEvalSumKey(evalSumKeysJoin)
        # kps=[]
        # kps.append(kp1)
        # kps.append(kp2)
        # kps.append(kp3)
        for k in range(N):
            if not kps[k].good():
                print("Key generation failed!")
                exit(1)

        sks=[]
        for k in range(N):
            sks.append(kps[k].secretKey)
        return cryptoContext, kps[-1].publicKey, sks