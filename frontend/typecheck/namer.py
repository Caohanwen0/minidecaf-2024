from typing import Protocol, TypeVar, cast

from frontend.ast.node import Node, NullType
from frontend.ast.tree import *
from frontend.ast.visitor import RecursiveVisitor, Visitor
from frontend.scope.globalscope import GlobalScope
from frontend.scope.scope import Scope, ScopeKind
from frontend.symbol.funcsymbol import FuncSymbol
from frontend.symbol.symbol import Symbol
from frontend.symbol.varsymbol import VarSymbol
from frontend.type.array import ArrayType
from frontend.type.type import DecafType
from utils.error import *
from utils.riscv import MAX_INT

"""
The namer phase: resolve all symbols defined in the abstract 
syntax tree and store them in symbol tables (i.e. scopes).
"""


class Namer(Visitor[Scope, None]):
    def __init__(self) -> None:
        pass

    # Entry of this phase
    def transform(self, program: Program) -> Program:
        # Global scope. You don't have to consider it until Step 6.
        program.globalScope = GlobalScope
        ctx = Scope(program.globalScope)

        program.accept(self, ctx)
        return program

    def visitProgram(self, program: Program, ctx: Scope) -> None:
        # Check if the 'main' function is missing
        if not program.hasMainFunc():
            raise DecafNoMainFuncError

        for func in program.functions().values():
            func.accept(self, ctx)

    def visitFunction(self, func: Function, ctx: Scope) -> None:
        func.body.accept(self, ctx)

    def visitBlock(self, block: Block, ctx: Scope) -> None:
        for child in block:
            child.accept(self, ctx)

    def visitReturn(self, stmt: Return, ctx: Scope) -> None:
        stmt.expr.accept(self, ctx)

    """
    def visitFor(self, stmt: For, ctx: Scope) -> None:

    1. Open a local scope for stmt.init.
    2. Visit stmt.init, stmt.cond, stmt.update.
    3. Open a loop in ctx (for validity checking of break/continue)
    4. Visit body of the loop.
    5. Close the loop and the local scope.
    """

    def visitIf(self, stmt: If, ctx: Scope) -> None:
        stmt.cond.accept(self, ctx)
        stmt.then.accept(self, ctx)

        # check if the else branch exists
        if not stmt.otherwise is NULL:
            stmt.otherwise.accept(self, ctx)

    def visitWhile(self, stmt: While, ctx: Scope) -> None:
        stmt.cond.accept(self, ctx)
        stmt.body.accept(self, ctx)

    def visitBreak(self, stmt: Break, ctx: Scope) -> None:
        """
        You need to check if it is currently within the loop.
        To do this, you may need to check 'visitWhile'.

        if not in a loop:
            raise DecafBreakOutsideLoopError()
        """
        raise NotImplementedError

    """
    def visitContinue(self, stmt: Continue, ctx: Scope) -> None:
    
    1. Refer to the implementation of visitBreak.
    """

    def visitDeclaration(self, decl: Declaration, ctx: Scope) -> None:
        """
        1. Use ctx.lookup to find if a variable with the same name has been declared.
        2. If not, build a new VarSymbol, and put it into the current scope using ctx.declare.
        3. Set the 'symbol' attribute of decl.
        4. If there is an initial value, visit it.
        """
        # stage 2
        if ctx.lookup(decl.ident.value) is not None:# if the variable has been declared
            raise DecafDeclConflictError(decl.ident.value)
        decl_var = VarSymbol(decl.ident.value, decl.var_t, False)
        ctx.declare(decl_var) # 将变量加入符号表
        
        decl.setattr('symbol', decl_var) # 设置symbol属性
        if decl.init_expr is not None:
            decl.init_expr.accept(self, ctx) # 访问初始化表达式
        return
        # raise NotImplementedError

    def visitAssignment(self, expr: Assignment, ctx: Scope) -> None:
        """
        1. Refer to the implementation of visitBinary.
        """
        # stage 2
        symbol = ctx.lookup(expr.lhs.value)
        if symbol is None:
            raise DecafUndefinedVarError(expr.lhs.value) # 未定义变量
        
        expr.lhs.setattr('symbol', symbol) # 设置symbol属性
        self.visitBinary(expr, ctx) # 访问二元表达式
        return 

        # raise NotImplementedError

    def visitUnary(self, expr: Unary, ctx: Scope) -> None:
        expr.operand.accept(self, ctx)

    def visitBinary(self, expr: Binary, ctx: Scope) -> None:
        expr.lhs.accept(self, ctx)
        expr.rhs.accept(self, ctx)

    def visitCondExpr(self, expr: ConditionExpression, ctx: Scope) -> None:
        """
        1. Refer to the implementation of visitBinary.
        """
        raise NotImplementedError

    def visitIdentifier(self, ident: Identifier, ctx: Scope) -> None:
        """
        1. Use ctx.lookup to find the symbol corresponding to ident.
        2. If it has not been declared, raise a DecafUndefinedVarError.
        3. Set the 'symbol' attribute of ident.
        """
        # stage 2
        symbol = ctx.lookup(ident.value) # lookup the symbol for the identifier
        
        if symbol is None: # if the symbol is not found
            raise DecafUndefinedVarError(ident.value)
        
        ident.setattr('symbol', symbol)
        return 
        # raise NotImplementedError

    def visitIntLiteral(self, expr: IntLiteral, ctx: Scope) -> None:
        value = expr.value
        if value > MAX_INT:
            raise DecafBadIntValueError(value)
