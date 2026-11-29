"""Remote job management. Supply HANPAN_SSH_PASSWORD via environment, never files."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import tarfile
import paramiko

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / '第一阶段_无预训练基线'
REMOTE = '/root/autodl-tmp/hanpan3/第一阶段_无预训练基线'
PYTHON = '/root/miniconda3/bin/python'


def run(client, command):
    _, stdout, stderr = client.exec_command(command, timeout=120)
    output = stdout.read().decode('utf-8', errors='replace')
    error = stderr.read().decode('utf-8', errors='replace')
    print(output, end='')
    if error:
        print(error, end='')
    code = stdout.channel.recv_exit_status()
    if code:
        raise RuntimeError(f'Remote command exit {code}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['upload', 'status', 'download'])
    args = p.parse_args()
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect('region-9.autodl.pro', port=48310, username='root',
                   password=os.environ['HANPAN_SSH_PASSWORD'], timeout=30)
    try:
        q = shlex.quote(REMOTE)
        if args.action == 'upload':
            LOCAL.mkdir(exist_ok=True)
            archive = LOCAL / '云端输入.tar.gz'
            with tarfile.open(archive, 'w:gz') as tar:
                tar.add(ROOT / '清洗结果' / '数据集', arcname='数据集')
                tar.add(ROOT / 'train_baselines.py', arcname='train_baselines.py')
            sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            run(client, f'test ! -e {q} && mkdir -p {q}')
            with client.open_sftp() as sftp:
                sftp.put(str(archive), REMOTE + '/云端输入.tar.gz')
            run(client, f"cd {q} && echo '{sha}  云端输入.tar.gz' | sha256sum -c - && tar -xzf 云端输入.tar.gz")
            command = f"cd {q} && (nohup {PYTHON} -u train_baselines.py --data 数据集 --output 实验结果 > 训练日志.txt 2>&1 < /dev/null & echo $! > 训练进程编号.txt)"
            run(client, 'bash -c ' + shlex.quote(command))
            print('Remote training dispatched.')
        elif args.action == 'status':
            run(client, f"cd {q} && tail -n 8 训练日志.txt; pgrep -af '[p]ython -u train_baselines.py' || true; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
        else:
            run(client, f"cd {q} && test -f 实验结果/最佳模型信息.json && tar --exclude='*/VGG16/最佳权重.pth' --exclude='*/GoogLeNet/最佳权重.pth' --exclude='*/ResNet34/最佳权重.pth' --exclude='*/ResNet50/最佳权重.pth' --exclude='*/MobileNetv2/最佳权重.pth' -czf 实验交付.tar.gz 实验结果 train_baselines.py 训练日志.txt && sha256sum 实验交付.tar.gz")
            archive = LOCAL / '实验交付.tar.gz'
            with client.open_sftp() as sftp:
                sftp.get(REMOTE + '/实验交付.tar.gz', str(archive))
            print('Local archive SHA256:', hashlib.sha256(archive.read_bytes()).hexdigest())
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    target = (LOCAL / member.name).resolve()
                    if not target.is_relative_to(LOCAL.resolve()) or member.issym() or member.islnk():
                        raise RuntimeError('Unsafe archive member')
                tar.extractall(LOCAL)
    finally:
        client.close()


if __name__ == '__main__':
    main()
