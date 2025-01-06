from typing import Optional

from frontend.symbol.symbol import Symbol

from .scope import Scope, ScopeKind

from utils.error import ScopeOverflowError

class ScopeStack:
    # stage 3 
    def __init__(self, globalScope: Scope) -> None:
        self.globalScope = globalScope
        self.scopeStack = [globalScope]
        self.scopeCount = 512 # the temporary scope count
        
        # stage 4
        self.loopCount = 0 # record the number of loops ("for" and "while" statements)

    # def open(self, scope: Scope) -> None:
    #     if len(self.scopeStack) >= self.scopeCount:
    #         raise ScopeOverflowError()
    #     else:
    #         self.scopeStack.append(scope)
            
    def open(self) -> None:
        if len(self.scopeStack) >= self.scopeCount:
            raise ScopeOverflowError()
        else:
            self.scopeStack.append(Scope(ScopeKind.LOCAL))
            
    def close(self) -> None:   
        self.scopeStack.pop()
        
    def top(self) -> Scope:
        if self.scopeStack:
            return self.scopeStack[len(self.scopeStack) - 1]
        else:
            return self.globalScope
        
    def declare(self, symbol: Symbol) -> None:
        self.top().declare(symbol)
        
    def isGlobalScope(self) -> bool:
        return self.top().isGlobalScope()
    
    def lookup(self, name: str) -> Optional[Symbol]:
        # stage 3
        return self.top().lookup(name)
    
    def lookupOverStack(self, name: str) -> Optional[Symbol]:
        for scope in reversed(self.scopeStack):
            if scope.containsKey(name):
                return scope.get(name)
        return None
    
    # stage 4
    def enterLoop(self) -> None:
        self.loopCount += 1
        
    def exitLoop(self) -> None:
        self.loopCount -= 1
        
    def insideLoop(self) -> None:
        return self.loopCount
    
    