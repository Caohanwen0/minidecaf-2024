from frontend.ast.node import Optional
from frontend.ast.tree import Function, Optional
from frontend.ast import node
from frontend.ast.tree import *
from frontend.ast.visitor import Visitor
from frontend.symbol.varsymbol import VarSymbol
from frontend.type.array import ArrayType
from utils.label.blocklabel import BlockLabel
from utils.label.funclabel import FuncLabel
from utils.tac import tacop
from utils.tac.temp import Temp
from utils.tac.tacinstr import *
from utils.tac.tacfunc import TACFunc
from utils.tac.tacprog import TACProg
from utils.tac.tacvisitor import TACVisitor
from typing import Dict

"""
The TAC generation phase: translate the abstract syntax tree into three-address code.
"""


class LabelManager:
    """
    A global label manager (just a counter).
    We use this to create unique (block) labels accross functions.
    """

    def __init__(self):
        self.nextTempLabelId = 0

    def freshLabel(self) -> BlockLabel:
        self.nextTempLabelId += 1
        return BlockLabel(str(self.nextTempLabelId))


class TACFuncEmitter:
    """
    Translates a minidecaf (AST) function into low-level TAC function.
    """

    def __init__(
        self, entry: FuncLabel, numArgs: int, arrays: Dict[str, VarSymbol], \
        p_arrays: List[VarSymbol], labelManager: LabelManager
    ) -> None:
        self.labelManager = labelManager
        self.func = TACFunc(entry, numArgs, arrays, p_arrays)
        self.emitLabel(entry)
        self.nextTempId = 0

        self.continueLabelStack = []
        self.breakLabelStack = []

    # To get a fresh new temporary variable.
    def freshTemp(self) -> Temp:
        temp = Temp(self.nextTempId)
        self.nextTempId += 1
        return temp

    # To get a fresh new label (for jumping and branching, etc).
    def freshLabel(self) -> Label:
        return self.labelManager.freshLabel()

    # To count how many temporary variables have been used.
    def getUsedTemp(self) -> int:
        return self.nextTempId

    # E.g., by calling 'emitAssignment', you add an assignment instruction at the end of current function.
    def emitAssignment(self, dst: Temp, src: Temp) -> Temp:
        self.func.add(Assign(dst, src))
        return src

    def emitLoad(self, value: Union[int, str]) -> Temp:
        temp = self.freshTemp()
        self.func.add(LoadImm4(temp, value))
        return temp

    def emitUnary(self, op: UnaryOp, operand: Temp) -> Temp:
        temp = self.freshTemp()
        self.func.add(Unary(op, temp, operand))
        return temp

    def emitUnarySelf(self, op: UnaryOp, operand: Temp) -> None:
        self.func.add(Unary(op, operand, operand))

    def emitBinary(self, op: BinaryOp, lhs: Temp, rhs: Temp) -> Temp:
        temp = self.freshTemp()
        self.func.add(Binary(op, temp, lhs, rhs))
        return temp

    def emitBinarySelf(self, op: BinaryOp, lhs: Temp, rhs: Temp) -> None:
        self.func.add(Binary(op, lhs, lhs, rhs))

    def emitBranch(self, target: Label) -> None:
        self.func.add(Branch(target))

    def emitCondBranch(self, op: CondBranchOp, cond: Temp, target: Label) -> None:
        self.func.add(CondBranch(op, cond, target))
    def emitParam(self, value: Temp) -> None: # stage 4
        self.func.add(Param(value))

    def emitCall(self, label: Label) -> Temp: # stage 4
        temp = self.freshTemp()
        self.func.add(Call(temp, label))
        return temp
    def emitReturn(self, value: Optional[Temp]) -> None:
        self.func.add(Return(value))

    def emitLabel(self, label: Label) -> None:
        self.func.add(Mark(label))

    def emitLoadAddress(self, symbol: VarSymbol): # stage 5
        addr = self.freshTemp()
        self.func.add(LoadAddress(symbol, addr))
        return addr

    def emitLoadIntLiteral(self, symbol: VarSymbol, offset: int = 0) -> Temp: # stage 5
        addr = self.emitLoadAddress(symbol)
        self.func.add(LoadIntLiteral(addr, addr, offset))
        return addr

    def emitLoadByAddress(self, addr: Temp): # stage 5
        dst = self.freshTemp()
        self.func.add(LoadIntLiteral(dst, addr, 0))
        return dst

    def emitStoreIntLiteral(self, symbol: VarSymbol, value: Temp, offset: int = 0) -> None: # stage 5
        addr = self.emitLoadAddress(symbol)
        self.func.add(StoreIntLiteral(value, addr, offset))

    def emitStoreByAddress(self, value: Temp, addr: Temp): # stage 5
        self.func.add(StoreIntLiteral(value, addr, 0))
    def emitMemo(self, content: str) -> None:
        self.func.add(Memo(content))

    def emitRaw(self, instr: TACInstr) -> None:
        self.func.add(instr)

    def emitEnd(self) -> TACFunc:
        if (len(self.func.instrSeq) == 0) or (not self.func.instrSeq[-1].isReturn()):
            self.func.add(Return(None))
        self.func.tempUsed = self.getUsedTemp()
        return self.func

    # To open a new loop (for break/continue statements)
    def openLoop(self, breakLabel: Label, continueLabel: Label) -> None:
        self.breakLabelStack.append(breakLabel)
        self.continueLabelStack.append(continueLabel)

    # To close the current loop.
    def closeLoop(self) -> None:
        self.breakLabelStack.pop()
        self.continueLabelStack.pop()

    # To get the label for 'break' in the current loop.
    def getBreakLabel(self) -> Label:
        return self.breakLabelStack[-1]

    # To get the label for 'continue' in the current loop.
    def getContinueLabel(self) -> Label:
        return self.continueLabelStack[-1]


class TACGen():
    # Entry of this phase
    def transform(self, program: Program) -> TACProg:
        labelManager = LabelManager()
        tacFuncs = []
        tacGlobalVars = program.globalVars() # stage 5
        for funcName, astFunc in program.functions().items():
            # in step9, you need to use real parameter count
            emitter = TACFuncEmitter(FuncLabel(funcName), len(astFunc.params.children), astFunc.arrays, astFunc.p_arrays, labelManager) # stage 5
            for child in astFunc.params.children: # stage 4
                child.accept(self, emitter)
            astFunc.body.accept(self, emitter)
            tacFuncs.append(emitter.emitEnd())
        return TACProg(tacFuncs, tacGlobalVars)

    def visitBlock(self, block: Block, mv: TACFuncEmitter) -> None:
        for child in block:
            child.accept(self, mv)

    # stage 4
    def visitParameter(self, param: Parameter, mv: TACFuncEmitter) -> None:
        param.getattr('symbol').temp = mv.freshTemp()
        
    def visitCall(self, call: Call, mv: TACFuncEmitter) -> None: # stage 4
        for arg in call.args.children:
            arg.accept(self, mv)
        for arg in call.args.children:
            mv.emitParam(arg.getattr("val"))
        call.setattr('val', mv.emitCall(FuncLabel(call.ident.value)))
    def visitReturn(self, stmt: Return, mv: TACFuncEmitter) -> None:
        stmt.expr.accept(self, mv)
        mv.emitReturn(stmt.expr.getattr("val"))

    def visitBreak(self, stmt: Break, mv: TACFuncEmitter) -> None:
        mv.emitBranch(mv.getBreakLabel())
        

    def visitIdentifier(self, ident: Identifier, mv: TACFuncEmitter) -> None:
        """
        1. Set the 'val' attribute of ident as the temp variable of the 'symbol' attribute of ident.
        """
        # stage 5
        # set the temp of symbol to val for ident
        symbol = ident.getattr('symbol')
        if isinstance(symbol.type, ArrayType):
            if symbol.isGlobal or symbol not in mv.func.p_arrays:
                ident.setattr('addr', mv.emitLoadAddress(symbol))
            else:
                ident.setattr('addr', symbol.temp)
            ident.setattr('val', ident.getattr('addr'))
        elif symbol.isGlobal:
            ident.setattr('val', mv.emitLoadIntLiteral(symbol))
        else:
            ident.setattr('val', symbol.temp)

    def visitDeclaration(self, decl: Declaration, mv: TACFuncEmitter) -> None:
        """
        1. Get the 'symbol' attribute of decl.
        2. Use mv.freshTemp to get a new temp variable for this symbol.
        3. If the declaration has an initial value, use mv.emitAssignment to set it.
        """
        # stage 2
        decl.getattr("symbol").temp = mv.freshTemp()
        if decl.init_expr is not NULL:
            if isinstance(decl.init_expr, InitList):
                symbol = decl.getattr("symbol")
                addr = mv.emitLoadAddress(symbol)
                elem_size = symbol.type.base.size
                interval = mv.emitLoad(elem_size)  
                for value_expr in decl.init_expr.value:
                    # 兼容 IntLiteral 或 int
                    if hasattr(value_expr, "accept"):  # AST 节点
                        value_expr.accept(self, mv)
                        value_temp = value_expr.getattr("val")
                    else:  # 直接是 int
                        value_temp = mv.emitLoad(value_expr)

                    # 写入当前数组位置
                    mv.emitStoreByAddress(value_temp, addr)
                    # addr += elem_size
                    mv.emitBinarySelf(tacop.TacBinaryOp.ADD, addr, interval)
            else:
                # stage 2
                decl.init_expr.accept(self, mv)
                mv.emitAssignment(decl.getattr("symbol").temp, decl.init_expr.getattr("val"))
    def visitIndexExpr(self, expr: IndexExpr, mv: TACFuncEmitter) -> None: # stage 4
        expr.base.setattr('slice', True)
        expr.base.accept(self, mv)
        expr.index.accept(self, mv)
        #! 递归计算偏移量
        addr = mv.emitLoad(expr.getattr('type').size)
        mv.emitBinarySelf(tacop.TacBinaryOp.MUL, addr, expr.index.getattr('val'))
        mv.emitBinarySelf(tacop.TacBinaryOp.ADD, addr, expr.base.getattr('addr'))
        expr.setattr('addr', addr)
        #! 递归计算完毕, 计算数组元素值
        if not expr.getattr('slice'):
            expr.setattr('val', mv.emitLoadByAddress(addr))

    def visitAssignment(self, expr: Assignment, mv: TACFuncEmitter) -> None:
        """
        1. Visit the right hand side of expr, and get the temp variable of left hand side.
        2. Use mv.emitAssignment to emit an assignment instruction.
        3. Set the 'val' attribute of expr as the value of assignment instruction.
        """
        # stage 2
        expr.rhs.accept(self, mv)
        
        if isinstance(expr.lhs, IndexExpr): # if leftvalue is array element
            expr.lhs.setattr('slice', True)
            expr.lhs.accept(self, mv)
            mv.emitStoreByAddress(expr.rhs.getattr('val'), expr.lhs.getattr('addr'))
        #! if lhs is global
        elif expr.lhs.getattr('symbol').isGlobal:
            mv.emitStoreIntLiteral(expr.lhs.getattr('symbol'), expr.rhs.getattr("val"))
        else:
            expr.lhs.accept(self, mv)
            #! set return value; update lhs;
            mv.emitAssignment(expr.lhs.getattr("symbol").temp, expr.rhs.getattr("val"))
        expr.setattr('val', expr.rhs.getattr("val"))
        # raise NotImplementedError

    def visitIf(self, stmt: If, mv: TACFuncEmitter) -> None:
        stmt.cond.accept(self, mv)

        if stmt.otherwise is NULL:
            skipLabel = mv.freshLabel()
            mv.emitCondBranch(
                tacop.CondBranchOp.BEQ, stmt.cond.getattr("val"), skipLabel
            )
            stmt.then.accept(self, mv)
            mv.emitLabel(skipLabel)
        else:
            skipLabel = mv.freshLabel()
            exitLabel = mv.freshLabel()
            mv.emitCondBranch(
                tacop.CondBranchOp.BEQ, stmt.cond.getattr("val"), skipLabel
            )
            stmt.then.accept(self, mv)
            mv.emitBranch(exitLabel)
            mv.emitLabel(skipLabel)
            stmt.otherwise.accept(self, mv)
            mv.emitLabel(exitLabel)

    def visitWhile(self, stmt: While, mv: TACFuncEmitter) -> None:
        beginLabel = mv.freshLabel()
        loopLabel = mv.freshLabel()
        breakLabel = mv.freshLabel()
        mv.openLoop(breakLabel, loopLabel)

        mv.emitLabel(beginLabel)
        stmt.cond.accept(self, mv)
        mv.emitCondBranch(tacop.CondBranchOp.BEQ, stmt.cond.getattr("val"), breakLabel)

        stmt.body.accept(self, mv)
        mv.emitLabel(loopLabel)
        mv.emitBranch(beginLabel)
        mv.emitLabel(breakLabel)
        mv.closeLoop()
        
    # stage 3
    # for loop
    def visitFor(self, stmt: For, mv: TACFuncEmitter) -> None:
        '''
        1. Emit the initialization code.
        2. Emit the begin label.
        3. If the condition is not NULL, emit the condition code and jump to the break label if the condition is false.
        4. Emit the body code.
        5. Emit the update code.
        6. Jump to the begin label.
        
        Note that stmt.cond may be NULL, which means an infinite loop. Need the BEQ instruction to jump to the break label.
        '''
        beginLabel = mv.freshLabel() 
        loopLabel = mv.freshLabel()
        breakLabel = mv.freshLabel()
        
        mv.openLoop(breakLabel, loopLabel)
        
        stmt.init.accept(self, mv)
        mv.emitLabel(beginLabel)
        
        if stmt.cond: # if the statement is null
            stmt.cond.accept(self, mv)
            mv.emitCondBranch(tacop.CondBranchOp.BEQ, stmt.cond.getattr("val"), breakLabel)

        stmt.body.accept(self, mv)
        mv.emitLabel(loopLabel)
        stmt.update.accept(self, mv)
        mv.emitBranch(beginLabel)
        mv.emitLabel(breakLabel)
        mv.closeLoop()

    # stage 3
    def visitContinue(self, stmt: Continue, mv: TACFuncEmitter) -> None:
        """
        The 'continue' statement jumps to the current loop's continue label.
        """
        mv.emitBranch(mv.getContinueLabel())
        
    # # stage 3
    # def visitNULL(self, nullNode: NULL, mv: TACFuncEmitter) -> None:
    #     """
    #     NULL node represents an empty statement or expression.
    #     It produces no TAC code.
    #     """
    #     return

    def visitUnary(self, expr: Unary, mv: TACFuncEmitter) -> None:
        expr.operand.accept(self, mv)

        op = {
            node.UnaryOp.Neg: tacop.TacUnaryOp.NEG,
            # You can add unary operations here.
            # stage 1
            node.UnaryOp.BitNot: tacop.TacUnaryOp.BitNot, # ~
            node.UnaryOp.LogicNot: tacop.TacUnaryOp.LogicNot, # !
        }[expr.op]
        expr.setattr("val", mv.emitUnary(op, expr.operand.getattr("val")))

    def visitBinary(self, expr: Binary, mv: TACFuncEmitter) -> None:
        expr.lhs.accept(self, mv)
        expr.rhs.accept(self, mv)

        op = {
            node.BinaryOp.Add: tacop.TacBinaryOp.ADD,
            node.BinaryOp.LogicOr: tacop.TacBinaryOp.LOR,
            # You can add binary operations here.
            # stage 1
            node.BinaryOp.Sub: tacop.TacBinaryOp.SUB, # -
            node.BinaryOp.Mul: tacop.TacBinaryOp.MUL, # *
            node.BinaryOp.Div: tacop.TacBinaryOp.DIV, # / 
            node.BinaryOp.Mod: tacop.TacBinaryOp.MOD, # %
            node.BinaryOp.LogicOr: tacop.TacBinaryOp.LOR,
            node.BinaryOp.LogicAnd: tacop.TacBinaryOp.LAnd,
            node.BinaryOp.EQ: tacop.TacBinaryOp.EQU, # ==
            node.BinaryOp.NE: tacop.TacBinaryOp.NEQ, # !=
            node.BinaryOp.LT: tacop.TacBinaryOp.SLT, # <
            node.BinaryOp.GT: tacop.TacBinaryOp.SGT, # >
            node.BinaryOp.LE: tacop.TacBinaryOp.LEQ, # <=
            node.BinaryOp.GE: tacop.TacBinaryOp.GEQ, # >= 
        }[expr.op]
        expr.setattr(
            "val", mv.emitBinary(op, expr.lhs.getattr("val"), expr.rhs.getattr("val"))
        )

    def visitCondExpr(self, expr: ConditionExpression, mv: TACFuncEmitter) -> None:
        """
        1. Refer to the implementation of visitIf and visitBinary.
        """
        # stage 3
        # step 7
        expr.cond.accept(self, mv)
        skipLabel = mv.freshLabel()
        exitLabel = mv.freshLabel()
        exprVal = expr.cond.getattr("val")
        mv.emitCondBranch(tacop.CondBranchOp.BEQ, exprVal, skipLabel)
        expr.then.accept(self, mv)
        mv.emitAssignment(exprVal, expr.then.getattr("val")) 
        mv.emitBranch(exitLabel)
        mv.emitLabel(skipLabel)
        expr.otherwise.accept(self, mv)
        mv.emitAssignment(exprVal, expr.otherwise.getattr("val"))
        mv.emitLabel(exitLabel)
        expr.setattr("val", exprVal)
        
        # raise NotImplementedError


    def visitIntLiteral(self, expr: IntLiteral, mv: TACFuncEmitter) -> None:
        expr.setattr("val", mv.emitLoad(expr.value))
