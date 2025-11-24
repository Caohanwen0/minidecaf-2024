from utils.tac.reg import Reg
from utils.tac.temp import Temp
from .tacop import *
from utils.label.label import Label, LabelKind
from typing import Final, Optional

# Backend TAC instructions
class BackendInstr:
    def __init__(
        self,
        kind: InstrKind,
        dsts: list[Temp | Reg],
        srcs: list[Temp | Reg],
        label: Optional[Label],
        instrString: Optional[str] = None,
    ) -> None:
        self.kind = kind
        self.dsts = dsts.copy()
        self.srcs = srcs.copy()
        self.label = label
        self.instrString = instrString

    def __str__(self) -> str:
        assert self.instrString is not None
        return self.instrString
    

    def nativeComment(comment: str):
        return BackendInstr(InstrKind.SEQ, [], [], None, comment)
    def isLabel(self) -> bool:
        return self.kind is InstrKind.LABEL

    def isSequential(self) -> bool:
        return self.kind == InstrKind.SEQ

    def isReturn(self) -> bool:
        return self.kind == InstrKind.RET
    
    def getRead(self) -> list[int]:
        return [src.index for src in self.srcs]

    def getWritten(self) -> list[int]:
        return [dst.index for dst in self.dsts]
    
    def fillRegs(self, dstRegs: list[Reg], srcRegs: list[Reg]) -> None:
        self.dsts = dstRegs
        self.srcs = srcRegs
    
    # stage 6
    def getReadTemps(self) -> list[Temp]:
        """
        返回实际为 Temp 的 srcs 列表（对象），不包含 Reg / Label / 其它。
        向后兼容：不改变 getRead() 的返回值（indices）。
        """
        res = []
        for s in self.srcs:
            # 只把 Temp 对象返回
            if isinstance(s, Temp):
                res.append(s)
        return res

    def getWrittenTemps(self) -> list[Temp]:
        """
        返回实际为 Temp 的 dsts 列表（对象）。
        """
        res = []
        for d in self.dsts:
            if isinstance(d, Temp):
                res.append(d)
        return res

    def getReadTempIndices(self) -> list[int]:
        """
        convenience：返回仅由 Temp 组成的 src 索引列表（>=0），方便现有 build_ig 使用 temp 索引语义。
        """
        return [t.index for t in self.getReadTemps()]

    def getWrittenTempIndices(self) -> list[int]:
        """
        convenience：返回仅由 Temp 组成的 dst 索引列表（>=0）。
        """
        return [t.index for t in self.getWrittenTemps()]
