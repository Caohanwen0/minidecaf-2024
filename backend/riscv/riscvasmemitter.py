from typing import Sequence, Tuple
from frontend.ast.tree import *
from utils.error import IllegalArgumentException
from utils.label.label import Label, LabelKind
from utils.riscv import Riscv, RvBinaryOp, RvUnaryOp
from utils.tac.reg import Reg
from utils.tac.tacfunc import TACFunc
from utils.tac.tacinstr import *
from utils.tac.tacvisitor import TACVisitor
from utils.asmcodeprinter import AsmCodePrinter
from utils.tac.backendinstr import BackendInstr
from ..subroutineinfo import SubroutineInfo

"""
RiscvAsmEmitter: an AsmEmitter for RiscV
"""


class RiscvAsmEmitter():
    def __init__(
        self,
        allocatableRegs: list[Reg],
        callerSaveRegs: list[Reg],
        globalVars: dict[str, Declaration], # stage 4
    ):
        self.allocatableRegs = allocatableRegs
        self.callerSaveRegs = callerSaveRegs
        self.printer = AsmCodePrinter()
    
        # the start of the asm code
        # int step10, you need to add the declaration of global var here
        # stage 5
        self.printer.println(".data")
        for symbol, decl in globalVars.items():
            if not decl.init_dim:
                self.printer.printGlobalVar(symbol, decl.getattr("symbol").initValue)
            if decl.init_dim and decl.init_expr:
                self.printer.printGlobalInitArray(symbol, decl.getattr("symbol").initValue)
        self.printer.println("")

        self.printer.println(".bss")
        for symbol, decl in globalVars.items():
            if decl.init_dim and not decl.init_expr:
                self.printer.printGlobalArray(symbol, decl.getattr("symbol").type.size)
        self.printer.println("")
        self.printer.println(".text")
        self.printer.println(".global main")
        self.printer.println("")

    # transform tac instrs to RiscV instrs
    # collect some info which is saved in SubroutineInfo for SubroutineEmitter
    def selectInstr(self, func: TACFunc) -> tuple[list[str], SubroutineInfo]:
        info = SubroutineInfo(func.entry, func.numArgs, func.arrays) # stage 4 
        selector: RiscvAsmEmitter.RiscvInstrSelector = (
            RiscvAsmEmitter.RiscvInstrSelector(func.entry, info)
        )
        for instr in func.getInstrSeq():
            instr.accept(selector)

        # print(f"\n[debug]TAC for function: {func.entry}")
        # for instr in func.getInstrSeq():
        #     print('current instr: ', instr)
        #     print('current instr.kind: ',instr.kind )

        return (selector.seq, info)

    # 进入子程序，创建 SubroutineEmitter
    # use info to construct a RiscvSubroutineEmitter
    def emitSubroutine(self, info: SubroutineInfo):
        return RiscvSubroutineEmitter(self, info)

    # return all the string stored in asmcodeprinter
    def emitEnd(self):
        return self.printer.close()

    class RiscvInstrSelector(TACVisitor):
        def __init__(self, entry: Label, info: SubroutineInfo) -> None:
            self.entry = entry
            self.info = info # stage 4
            self.seq = []

        def visitOther(self, instr: TACInstr) -> None:
            raise NotImplementedError("RiscvInstrSelector visit{} not implemented".format(type(instr).__name__))
        
        # stage 6
        def visitLoadFromStack(self, instr: LoadFromStack) -> None:
            """
            将 TAC 的 LoadFromStack(dst, slot) 转为 native load
            我们在 InterferenceGraph/rewrite_program 中使用 slot 作为相对于 SP 的偏移整数。
            这里把它转换为 NativeLoadWord(dst, SP, slot) —— 后续在子例程 emitFunc 时会替换 Temp->Reg。
            """
            # dst is a Temp; we create a NativeLoadWord-like BackendInstr (consistent with other seq instrs)
            self.seq.append(Riscv.NativeLoadWord(instr.dsts[0], Riscv.SP, instr.slot))

        def visitStoreToStack(self, instr: StoreToStack) -> None:
            """
            将 TAC 的 StoreToStack(src, slot) 转为 native store
            """
            self.seq.append(Riscv.NativeStoreWord(instr.srcs[0], Riscv.SP, instr.slot))

        # step 2
        
        def visitAssign(self, instr: Assign) -> None:
            self.seq.append(Riscv.Move(instr.dst, instr.src))
            
        # in step11, you need to think about how to deal with globalTemp in almost all the visit functions. 
        def visitReturn(self, instr: Return) -> None:
            if instr.value is not None:
                self.seq.append(Riscv.Move(Riscv.A0, instr.value))
            else:
                self.seq.append(Riscv.LoadImm(Riscv.A0, 0))
            self.seq.append(Riscv.JumpToEpilogue(self.entry))

        def visitLoadAddress(self, instr: LoadAddress) -> None:
            if instr.symbol.isGlobal:
                self.seq.append(Riscv.LoadAddress(instr.symbol.name, instr.dsts[0]))
            else:
                self.seq.append(Riscv.ImmAdd(instr.dsts[0], Riscv.SP, self.info.offsets[instr.symbol.name]))

        def visitLoadIntLiteral(self, instr: LoadIntLiteral) -> None:
            self.seq.append(Riscv.LoadIntLiteral(instr.dsts[0], instr.srcs[0], instr.offset)) 

        def visitStoreIntLiteral(self, instr: StoreIntLiteral) -> None:
            self.seq.append(Riscv.StoreIntLiteral(instr.srcs[0], instr.srcs[1], instr.offset))

        def visitMark(self, instr: Mark) -> None:
            self.seq.append(Riscv.RiscvLabel(instr.label))

        def visitParam(self, instr: Param) -> None:
            self.seq.append(Riscv.Param(instr.param))

        def visitCall(self, instr: Call) -> None:
            self.seq.append(Riscv.Call(instr.label))
            self.seq.append(Riscv.Move(instr.param, Riscv.A0))
        def visitLoadImm4(self, instr: LoadImm4) -> None:
            self.seq.append(Riscv.LoadImm(instr.dst, instr.value))

        def visitUnary(self, instr: Unary) -> None:
            op = {
                TacUnaryOp.NEG: RvUnaryOp.NEG,
                # You can add unary operations here.
                # stage 1
                TacUnaryOp.BitNot: RvUnaryOp.NOT,
                TacUnaryOp.LogicNot: RvUnaryOp.SEQZ,
            }[instr.op]
            self.seq.append(Riscv.Unary(op, instr.dst, instr.operand))

        def visitBinary(self, instr: Binary) -> None:
            """
            For different tac operation, you should translate it to different RiscV code
            A tac operation may need more than one RiscV instruction
            """
            if instr.op == TacBinaryOp.LOR:
                self.seq.append(Riscv.Binary(RvBinaryOp.OR, instr.dst, instr.lhs, instr.rhs))
                self.seq.append(Riscv.Unary(RvUnaryOp.SNEZ, instr.dst, instr.dst))
            elif instr.op == TacBinaryOp.LAnd:
                self.seq.append(Riscv.Unary(RvUnaryOp.SNEZ, instr.dst, instr.lhs))
                self.seq.append(Riscv.Binary(RvBinaryOp.SUB, instr.dst, Riscv.ZERO, instr.dst))
                self.seq.append(Riscv.Binary(RvBinaryOp.AND, instr.dst, instr.dst, instr.rhs))
                self.seq.append(Riscv.Unary(RvUnaryOp.SNEZ, instr.dst, instr.dst))
            elif instr.op == TacBinaryOp.EQU:
                self.seq.append(Riscv.Binary(RvBinaryOp.SUB, instr.dst, instr.lhs, instr.rhs))
                self.seq.append(Riscv.Unary(RvUnaryOp.SEQZ, instr.dst, instr.dst))
            elif instr.op == TacBinaryOp.NEQ:
                self.seq.append(Riscv.Binary(RvBinaryOp.SUB, instr.dst, instr.lhs, instr.rhs))
                self.seq.append(Riscv.Unary(RvUnaryOp.SNEZ, instr.dst, instr.dst))
            elif instr.op == TacBinaryOp.LEQ:
                self.seq.append(Riscv.Binary(RvBinaryOp.SUB, instr.dst, instr.rhs, instr.lhs))
                self.seq.append(Riscv.Unary(RvUnaryOp.SLTZ, instr.dst, instr.dst))
                self.seq.append(Riscv.Unary(RvUnaryOp.SEQZ, instr.dst, instr.dst))
            elif instr.op == TacBinaryOp.GEQ:
                self.seq.append(Riscv.Binary(RvBinaryOp.SUB, instr.dst, instr.rhs, instr.lhs))
                self.seq.append(Riscv.Unary(RvUnaryOp.SGTZ, instr.dst, instr.dst))
                self.seq.append(Riscv.Unary(RvUnaryOp.SEQZ, instr.dst, instr.dst))
            else:
                op = {
                    TacBinaryOp.ADD: RvBinaryOp.ADD,
                    # You can add binary operations here.
                    # stage 1
                    TacBinaryOp.SUB: RvBinaryOp.SUB,
                    TacBinaryOp.MUL: RvBinaryOp.MUL,
                    TacBinaryOp.DIV: RvBinaryOp.DIV,
                    TacBinaryOp.MOD: RvBinaryOp.REM,
                    TacBinaryOp.SLT: RvBinaryOp.SLT,
                    TacBinaryOp.SGT: RvBinaryOp.SGT,
                }[instr.op]
                self.seq.append(Riscv.Binary(op, instr.dst, instr.lhs, instr.rhs))

        def visitCondBranch(self, instr: CondBranch) -> None:
            self.seq.append(Riscv.Branch(instr.cond, instr.label))
        
        def visitBranch(self, instr: Branch) -> None:
            self.seq.append(Riscv.Jump(instr.target))

        # in step9, you need to think about how to pass the parameters and how to store and restore callerSave regs
        # in step11, you need to think about how to store the array 
"""
RiscvAsmEmitter: an SubroutineEmitter for RiscV
"""

class RiscvSubroutineEmitter():
    def __init__(self, emitter: RiscvAsmEmitter, info: SubroutineInfo) -> None:
        self.info = info
        self.printer = emitter.printer
        
        # stage 4
        # + 8 is for the RA and S0 reg 
        self.nextLocalOffset = 4 * len(Riscv.CalleeSaved) + self.info.size + 8
        
        # the buf which stored all the NativeInstrs in this function
        self.buf: list[BackendInstr] = []

        # from temp to int
        # record where a temp is stored in the stack
        self.offsets = {}

        self.printer.printLabel(info.funcLabel)

        # in step9, step11 you can compute the offset of local array and parameters here

    def emitComment(self, comment: str) -> None:
        # you can add some log here to help you debug
        pass

    # store some param to stack
    def emitStoreParamToStack(self, src: Temp, index: int) -> None:
        self.buf.append(Riscv.SPAdd(-4))
        self.buf.append(Riscv.NativeLoadWord(Riscv.T0, Riscv.SP, self.offsets[src.index] + 4 * index + 4))
        self.buf.append(Riscv.NativeStoreWord(Riscv.T0, Riscv.SP, 0))

    # load some param from stack
    def emitLoadParamFromStack(self, dst: Reg, index: int) -> None:
        self.buf.append(Riscv.NativeLoadWord(dst, Riscv.FP, 4 * (index - 8)))
    # store some temp to stack
    # usually happen when reaching the end of a basicblock
    # in step9, you need to think about the fuction parameters here
    def emitStoreToStack(self, src: Reg) -> None:
        if src.temp.index not in self.offsets:
            self.offsets[src.temp.index] = self.nextLocalOffset
            self.nextLocalOffset += 4
        self.buf.append(
            Riscv.NativeStoreWord(src, Riscv.SP, self.offsets[src.temp.index])
        )

    # load some temp from stack
    # usually happen when using a temp which is stored to stack before
    # in step9, you need to think about the fuction parameters here
    def emitLoadFromStack(self, dst: Reg, src: Temp):
        # print("[DEBUG]emitLoadFromStack start: offsets keys:", list(self.offsets.keys()))
        # print("[DEBUG]emitLoadFromStack start: trying to load:", src.index)
        if src.index not in self.offsets:
            raise IllegalArgumentException()
        else:
            self.buf.append(
                Riscv.NativeLoadWord(dst, Riscv.SP, self.offsets[src.index])
            )

    # add a NativeInstr to buf
    # when calling the fuction emitFunc, all the instr in buf will be transformed to RiscV code
    def emitAsm(self, instr: BackendInstr):
        self.buf.append(instr)

    def emitLabel(self, label: Label):
        instr = Riscv.RiscvLabel(label)
        assert (instr != None)
        self.buf.append(instr)

    def emitReg(self, dst: Reg, src: Temp):
        instr = Riscv.Move(dst, src)
        assert (instr != None)
        self.buf.append(instr)

    # restore stack after calling a function
    def emitRestoreStackPointer(self, offset:int) -> None:
        instr = Riscv.SPAdd(offset)
        assert (instr != None)
        self.buf.append(instr)

    def emitFunc(self):
        # # debug
        # print(f"[DEBUG] emitFunc for {self.info.funcLabel.name}")
        # print(f"  info.size = {self.info.size}")
        # print(f"  nextLocalOffset = {self.nextLocalOffset}")
        # print(f"  epilogue label = {self.info.funcLabel.name + Riscv.EPILOGUE_SUFFIX}")

        self.printer.printComment("start of prologue")
        # storing RA and CalleeSaved regs
        self.printer.printInstr(Riscv.SPAdd(-self.nextLocalOffset))
        self.printer.printInstr(Riscv.NativeStoreWord(Riscv.RA, Riscv.SP, 4 * len(Riscv.CalleeSaved) + self.info.size))
        self.printer.printInstr(Riscv.NativeStoreWord(Riscv.FP, Riscv.SP, 4 * len(Riscv.CalleeSaved) + self.info.size + 4))
        self.printer.printInstr(Riscv.FPAdd(self.nextLocalOffset))

        # in step9, you need to think about how to store RA here
        # you can get some ideas from how to save CalleeSaved regs
        for i in range(len(Riscv.CalleeSaved)):
            if Riscv.CalleeSaved[i].isUsed():
                self.printer.printInstr(
                    Riscv.NativeStoreWord(Riscv.CalleeSaved[i], Riscv.SP, 4 * i + self.info.size)
                )

        self.printer.printComment("end of prologue")
        self.printer.println("")

        self.printer.printComment("start of body")

        # in step9, you need to think about how to pass the parameters here
        # you can use the stack or regs
        for instr in self.buf:
            self.printer.printInstr(instr)

        self.printer.printComment("end of body")
        self.printer.println("")

        self.printer.printLabel(
            Label(LabelKind.TEMP, self.info.funcLabel.name + Riscv.EPILOGUE_SUFFIX)
        )
        self.printer.printComment("start of epilogue")
        
        # stage 4
        self.printer.printInstr(Riscv.NativeLoadWord(Riscv.RA, Riscv.SP, 4 * len(Riscv.CalleeSaved) + self.info.size))
        self.printer.printInstr(Riscv.NativeLoadWord(Riscv.FP, Riscv.SP, 4 * len(Riscv.CalleeSaved) + self.info.size + 4))

        for i in range(len(Riscv.CalleeSaved)):
            if Riscv.CalleeSaved[i].isUsed():
                assert Riscv.CalleeSaved[i] is not None
                # assert len(Riscv.CalleeSaved[i]) > 0
                self.printer.printInstr(
                    Riscv.NativeLoadWord(Riscv.CalleeSaved[i], Riscv.SP, 4 * i + self.info.size)
                )

        self.printer.printInstr(Riscv.SPAdd(self.nextLocalOffset))
        self.printer.printComment("end of epilogue")
        self.printer.println("")

        self.printer.printInstr(Riscv.NativeReturn())
        self.printer.println("")
