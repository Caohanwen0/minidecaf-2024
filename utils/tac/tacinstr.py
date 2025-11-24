from enum import Enum, auto, unique
from typing import Any, Optional, Union

from utils.label.label import Label
from utils.tac.reg import Reg
from utils.tac.backendinstr import BackendInstr
from .tacop import *
from .tacvisitor import TACVisitor
from .temp import Temp

class TACInstr:
    def __init__(
        self,
        kind: InstrKind,
        dsts: list[Temp],
        srcs: list[Temp],
        label: Optional[Label],
    ) -> None:
        self.kind = kind
        self.dsts = dsts.copy()
        self.srcs = srcs.copy()
        self.label = label

    def getRead(self) -> list[int]:
        return [src.index for src in self.srcs]

    def getWritten(self) -> list[int]:
        return [dst.index for dst in self.dsts]

    def isLabel(self) -> bool:
        return self.kind is InstrKind.LABEL

    def isSequential(self) -> bool:
        return self.kind == InstrKind.SEQ

    def isReturn(self) -> bool:
        return self.kind == InstrKind.RET
    
    # stage 4
    #! TACInstr -> BackendInstr for riscv output
    def toNative(self, dstRegs: list[Reg], srcRegs: list[Reg]) -> BackendInstr:
        # oldDsts = dstRegs
        # oldSrcs = srcRegs
        oldDsts = self.dsts
        oldSrcs = self.srcs
        self.dsts = dstRegs
        self.srcs = srcRegs
        instrString = self.__str__()
        newInstr = BackendInstr(self.kind, dstRegs, srcRegs, self.label, instrString)
        self.dsts = oldDsts
        self.srcs = oldSrcs
        return newInstr
    def accept(self, v: TACVisitor) -> None:
        pass
    
    # stage 6
    def isMoveInstruction(self) -> bool: # stage 6
        """
        默认返回 False。某些 TAC 指令（例如 Assign）会覆盖为 True。
        build_interference_graph 可以优先调用此方法来判断是否是 move(copy) 指令。
        """
        return False

# Assignment instruction.
class Assign(TACInstr):
    def __init__(self, dst: Temp, src: Temp) -> None:
        super().__init__(InstrKind.SEQ, [dst], [src], None)
        self.dst = dst
        self.src = src

    def __str__(self) -> str:
        return "%s = %s" % (self.dst, self.src)

    def accept(self, v: TACVisitor) -> None:
        v.visitAssign(self)

    def isMoveInstruction(self) -> bool: # stage 6 
        # Assign(dst, src) 明确就是 copy 指令
        return True
    
# Loading an immediate 32-bit constant.
class LoadImm4(TACInstr):
    def __init__(self, dst: Temp, value: int) -> None:
        super().__init__(InstrKind.SEQ, [dst], [], None)
        self.dst = dst
        self.value = value

    def __str__(self) -> str:
        return "%s = %d" % (self.dst, self.value)

    def accept(self, v: TACVisitor) -> None:
        v.visitLoadImm4(self)


# Unary operations.
class Unary(TACInstr):
    def __init__(self, op: TacUnaryOp, dst: Temp, operand: Temp) -> None:
        super().__init__(InstrKind.SEQ, [dst], [operand], None)
        self.op = op
        self.dst = dst
        self.operand = operand

    def __str__(self) -> str:
        
        opStr = {
            TacUnaryOp.NEG: "-",
            TacUnaryOp.BitNot: "~",
            TacUnaryOp.LogicNot: "!",
        }[self.op]
        return "%s = %s %s" % (self.dst, opStr, self.operand)

    def accept(self, v: TACVisitor) -> None:
        v.visitUnary(self)


# Binary Operations.
class Binary(TACInstr):
    def __init__(self, op: TacBinaryOp, dst: Temp, lhs: Temp, rhs: Temp) -> None:
        super().__init__(InstrKind.SEQ, [dst], [lhs, rhs], None)
        self.op = op
        self.dst = dst
        self.lhs = lhs
        self.rhs = rhs

    def __str__(self) -> str:
        opStr = {
            TacBinaryOp.ADD: "+",
            TacBinaryOp.SUB: "-",
            TacBinaryOp.MUL: "*",
            TacBinaryOp.DIV: "/",
            TacBinaryOp.MOD: "%",
            TacBinaryOp.EQU: "==",
            TacBinaryOp.NEQ: "!=",
            TacBinaryOp.SLT: "<",
            TacBinaryOp.LEQ: "<=",
            TacBinaryOp.SGT: ">",
            TacBinaryOp.GEQ: ">=",
            TacBinaryOp.LAnd: "&&",
            TacBinaryOp.LOR: "||",
        }[self.op]
        return "%s = (%s %s %s)" % (self.dst, self.lhs, opStr, self.rhs)

    def accept(self, v: TACVisitor) -> None:
        v.visitBinary(self)


# Branching instruction.
class Branch(TACInstr):
    def __init__(self, target: Label) -> None:
        super().__init__(InstrKind.JMP, [], [], target)
        self.target = target

    def __str__(self) -> str:
        return "branch %s" % str(self.target)

    def accept(self, v: TACVisitor) -> None:
        v.visitBranch(self)


# Branching with conditions.
class CondBranch(TACInstr):
    def __init__(self, op: CondBranchOp, cond: Temp, target: Label) -> None:
        super().__init__(InstrKind.COND_JMP, [], [cond], target)
        self.op = op
        self.cond = cond
        self.target = target

    def __str__(self) -> str:
        return "if (%s %s) branch %s" % (
            self.cond,
            "== 0" if self.op == CondBranchOp.BEQ else "!= 0",
            str(self.target),
        )

    def accept(self, v: TACVisitor) -> None:
        v.visitCondBranch(self)

# stage 4
class Param(TACInstr):
    def __init__(self, param: Temp) -> None:
        super().__init__(InstrKind.PARAM, [], [param], None)
        self.param = param

    def __str__(self) -> str:
        return "PARAM " + str(self.param)

    def accept(self, v: TACVisitor) -> None:
        v.visitParam(self)


# stage 4
class Call(TACInstr):
    def __init__(self, param: Temp, label: Label) -> None:
        super().__init__(InstrKind.CALL, [param], [], label)
        self.param = param
        self.label = label

    def __str__(self) -> str:
        return str(self.param) + " = CALL %s" % str(self.label)

    def accept(self, v: TACVisitor) -> None:
        v.visitCall(self)


# Return instruction.
class Return(TACInstr):
    def __init__(self, value: Optional[Temp]) -> None:
        if value is None:
            super().__init__(InstrKind.RET, [], [], None)
        else:
            super().__init__(InstrKind.RET, [], [value], None)
        self.value = value

    def __str__(self) -> str:
        return "return" if (self.value is None) else ("return " + str(self.value))

    def accept(self, v: TACVisitor) -> None:
        v.visitReturn(self)


# stage 5
class LoadAddress(TACInstr):
    def __init__(self, symbol, dst: Temp):
        super().__init__(InstrKind.SEQ, [dst], [], None)
        self.symbol = symbol

    def __str__(self) -> str:
        return "%s = LOAD_SYMBOL %s" % (self.dsts[0], self.symbol.name)

    def accept(self, v: TACVisitor) -> None:
        return v.visitLoadAddress(self)


# stage 5
class LoadIntLiteral(TACInstr):
    def __init__(self, dst: Temp, base: Temp, offset: int):
        super().__init__(InstrKind.SEQ, [dst], [base], None)
        self.offset = offset

    def __str__(self) -> str:
        return "%s = LOAD %s, %d" % (self.dsts[0], self.srcs[0], self.offset)

    def accept(self, v: TACVisitor) -> None:
        return v.visitLoadIntLiteral(self)


# stage 5
class StoreIntLiteral(TACInstr):
    def __init__(self, src: Temp, base: Temp, offset: int):
        super().__init__(InstrKind.SEQ, [], [src, base], None)
        self.offset = offset

    def __str__(self) -> str:
        return "STORE %s %s, %d" % (self.srcs[0], self.srcs[1], self.offset)

    def accept(self, v: TACVisitor) -> None:
        return v.visitStoreIntLiteral(self)


# Annotation (used for debugging).
class Memo(TACInstr):
    def __init__(self, msg: str) -> None:
        super().__init__(InstrKind.SEQ, [], [], None)
        self.msg = msg

    def __str__(self) -> str:
        return "memo '%s'" % self.msg

    def accept(self, v: TACVisitor) -> None:
        v.visitMemo(self)


# Label (function entry or branching target).
class Mark(TACInstr):
    def __init__(self, label: Label) -> None:
        super().__init__(InstrKind.LABEL, [], [], label)

    def __str__(self) -> str:
        return "%s:" % str(self.label)

    def accept(self, v: TACVisitor) -> None:
        v.visitMark(self)


# stage 6
class LoadFromStack(TACInstr):
    """
    表示从栈槽加载到临时变量：dst = LOAD_STACK(slot)
    slot 是相对于 SP 的偏移（int），与后端 emitter 的约定一致
    """
    def __init__(self, dst: Temp, slot: int):
        super().__init__(InstrKind.SEQ, [dst], [], None)
        self.slot = slot

    def __str__(self) -> str:
        return "%s = LOAD_STACK %d" % (self.dsts[0], self.slot)

    def accept(self, v: TACVisitor) -> None:
        # 需要在 tacvisitor 中添加 visitLoadFromStack
        return v.visitLoadFromStack(self)

class StoreToStack(TACInstr):
    """
    表示把临时变量存回栈槽：STORE_STACK(src -> slot)
    """
    def __init__(self, src: Temp, slot: int):
        super().__init__(InstrKind.SEQ, [], [src], None)
        self.slot = slot

    def __str__(self) -> str:
        return "STORE_STACK %s -> %d" % (self.srcs[0], self.slot)

    def accept(self, v: TACVisitor) -> None:
        # 需要在 tacvisitor 中添加 visitStoreToStack
        return v.visitStoreToStack(self)