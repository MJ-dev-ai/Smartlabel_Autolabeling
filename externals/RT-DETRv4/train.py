"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import atexit
import builtins
import os
import sys
# Direct script execution and package imports must share the same registry.
if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch.multiprocessing as mp

from rtdetrv4.engine.misc import dist_utils
from rtdetrv4.engine.core import YAMLConfig, yaml_utils
from rtdetrv4.engine.solver import TASKS

debug=False

if debug:
    import torch
    def custom_repr(self):
        """텐서의 원래 문자열 표현 앞에 형태 정보를 붙인다.

        Args:
            self (torch.Tensor): 선택적 디버그 출력에 사용할 텐서.

        Returns:
            str: 형태 정보를 앞에 붙인 원래 텐서 표현."""
        return f'{{Tensor:{tuple(self.shape)}}} {original_repr(self)}'
    original_repr = torch.Tensor.__repr__
    torch.Tensor.__repr__ = custom_repr

def train( 
    cfg: YAMLConfig,
    *,
    test_only: bool = False,
    print_rank: int = 0,
    print_method: str = "builtin",
    local_rank: int | None = None,
) -> None:
    """확정된 RT-DETR 설정을 등록된 학습기에 전달하여 실행한다.

    난수 시드와 실행 환경을 준비한 뒤 solver.fit() 또는 solver.val()을 호출한다.
    YAML을 다시 읽지 않고 전달받은 설정 객체를 사용한다. 생성된 기록기를 닫고
    직접 준비한 분산 실행 환경을 정리하며 출력 함수와 공유 방식을 복원한다.

    Args:
        cfg (YAMLConfig): output_dir과 등록된 task를 포함한 실행 설정.
            학습 시 epoches는 양의 정수여야 하며 resume과 tuning은 동시에 사용할 수 없다.
            캐시된 객체와 설정은 갱신될 수 있다.
        test_only (bool): 학습 대신 검증만 수행할지 여부. 기본값 False.
        print_rank (int): 출력이 허용되는 프로세스 순위. 기본값 0.
        print_method (str): 출력 방식. builtin 또는 rich.
        local_rank (int | None): LOCAL_RANK 환경 변수가 없을 때 설정할 값.

    Returns:
        None: 학습기가 cfg.output_dir에 결과를 저장한다.
            잘못된 설정이나 실행 오류는 필요한 자원 정리 후 호출자에게 전달한다."""
    if cfg.tuning and cfg.resume:
        raise ValueError("resume and tuning cannot be used together.")
    if cfg.yaml_cfg.get("task") not in TASKS:
        raise ValueError(f"Unsupported task: {cfg.yaml_cfg.get('task')!r}")
    if not cfg.output_dir:
        raise ValueError("output_dir is required.")
    if not test_only and (not isinstance(cfg.epoches, int) or cfg.epoches <= 0):
        raise ValueError("epoches must be a positive integer.")

    previous_strategy = mp.get_sharing_strategy()
    previous_rank = os.environ.get("LOCAL_RANK")
    previous_print = builtins.print
    was_distributed = dist_utils.is_dist_available_and_initialized()
    try:
        if 'file_system' in mp.get_all_sharing_strategies():
            mp.set_sharing_strategy('file_system')
        if local_rank is not None:
            os.environ.setdefault('LOCAL_RANK', str(local_rank))
        if was_distributed:
            if cfg.seed is not None:
                dist_utils.setup_seed(cfg.seed)
        else:
            dist_utils.setup_distributed(print_rank, print_method, seed=cfg.seed)

        if cfg.resume or cfg.tuning:
            if 'HGNetv2' in cfg.yaml_cfg:
                cfg.yaml_cfg['HGNetv2']['pretrained'] = False

        solver = TASKS[cfg.yaml_cfg['task']](cfg)
        if test_only:
            solver.val()
        else:
            solver.fit()
    finally:
        try:
            # Do not access cfg.writer here: that property creates a new writer.
            writer = cfg._writer
            if writer is not None:
                atexit.unregister(writer.close)
                writer.close()
                cfg._writer = None
        finally:
            try:
                if not was_distributed:
                    dist_utils.cleanup()
            finally:
                builtins.print = previous_print
                mp.set_sharing_strategy(previous_strategy)
                if local_rank is not None and previous_rank is None:
                    os.environ.pop('LOCAL_RANK', None)


def main(args: argparse.Namespace) -> None:
    """입력 인자를 YAMLConfig로 변환하고 학습기 실행을 요청한다.

    update 값을 해석한 뒤 None이 아닌 입력 인자로 덮어쓰고,
    병합된 설정과 실행 환경 옵션을 train()에 전달한다.

    Args:
        args (argparse.Namespace): config, update, test_only, print_rank,
            print_method, local_rank 및 덮어쓸 학습 설정을 포함한 인자.

    Returns:
        None: 학습 또는 검증을 수행한다. 실행 오류는 호출자에게 전달한다."""
    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({
        k: v for k, v in vars(args).items()
        if k != 'update' and v is not None
    })
    cfg = YAMLConfig(args.config, **update_dict)
    train(
        cfg, test_only=args.test_only, print_rank=args.print_rank,
        print_method=args.print_method, local_rank=args.local_rank,
    )


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # priority 0
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str, help='resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, help='tuning from checkpoint')
    parser.add_argument('-d', '--device', type=str, help='device',)
    parser.add_argument('--seed', type=int, help='exp reproducibility')
    parser.add_argument('--use-amp', action='store_true', default=None, help='auto mixed precision training')
    parser.add_argument('--output-dir', type=str, help='output directoy')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summry')
    parser.add_argument('--test-only', action='store_true', default=False,)

    # priority 1
    parser.add_argument('-u', '--update', nargs='+', help='update yaml config')

    # env
    parser.add_argument('--print-method', type=str, default='builtin', help='print method')
    parser.add_argument('--print-rank', type=int, default=0, help='print rank id')

    parser.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int, help='local rank id')
    args = parser.parse_args()

    main(args)
