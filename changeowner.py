import sys, os
import subprocess


def change_owner(uid, gid, folder):
    command = ['chown', '-R', f'{uid}:{gid}', folder]
    try:
        subprocess.run(command, check=True)
        print(f'Successfully changed ownership of {folder} to {uid}:{gid}')
    except subprocess.CalledProcessError as e:
        print(f'Error changing ownership: {e}')

def main(namespace_name='search-ranking-rno-h100'):
    import pykrylov as krylov
    session = krylov.Session(namespace=namespace_name)
    task = krylov.Task(change_owner, args=[123963, 123986, "/data/ebay-rno/notebooks/rzhang5/"],)

    run_id = session.submit_experiment(task, "rzhang", experiment_name="changeowner")
    print(run_id)


if __name__ == '__main__':
    ns = os.environ['KRYLOV_NAMESPACE'] if 'KRYLOV_NAMESPACE' in os.environ else 'ebay'
    main(namespace_name=ns)