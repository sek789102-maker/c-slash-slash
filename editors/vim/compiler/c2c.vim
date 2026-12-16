" :make support for C//: `:make` type-checks the current file; errors go to the quickfix list.
if exists("current_compiler") | finish | endif
let current_compiler = "c2c"
CompilerSet makeprg=c2c\ check\ %
CompilerSet errorformat=%f:%l:%c:\ %trror:\ %m,%f:%l:%c:\ %tarning:\ %m,%-G%.%#
