" Vim syntax file for C// (C-Slash-Slash, .c2)
if exists("b:current_syntax") | finish | endif

syn keyword c2Control     if else while for in break continue return parallel simd reduce launch
syn keyword c2Storage     let var const mut volatile inline extern import as
syn keyword c2Structure   struct nextgroup=c2TypeName skipwhite
syn keyword c2Function    fn nextgroup=c2FuncName skipwhite
syn keyword c2Boolean     true false
syn keyword c2Type        i8 i16 i32 i64 u8 u16 u32 u64 f16 bf16 f32 f64 bool str int8
syn keyword c2Type        tensor vec atomic device
syn keyword c2Builtin     print grad value_and_grad hvp jvp gradcheck vmap sqrt exp log tanh sin
syn keyword c2Builtin     cos round floor ceil sigmoid relu gelu step sign gelu_grad now threads
syn keyword c2Builtin     abs min max fma exit cstr mmio_sim atomic_load atomic_store atomic_add atomic_sub atomic_cas
syn keyword c2Builtin     device_alloc to_device to_host global_id thread_id block_id block_dim grid_dim zeros_like clone detach full_like
syn keyword c2Builtin     reshape numel flatten unflatten resize bytes read_file write_file print_text to_bits from_bits __tape_push
syn keyword c2Builtin     __tape_pop __tape_len __tape_clear einsum take scatter_add unfold fold arg_count arg flush sleep_ms
syn keyword c2Builtin     tcp_listen tcp_connect tcp_port tcp_accept tcp_read tcp_write tcp_eof tcp_close zeros full shape transpose
syn keyword c2Builtin     softmax log_softmax layernorm sum save load vload vstore splat hsum
syn match   c2FuncName    "\h\w*" contained
syn match   c2TypeName    "\h\w*" contained
syn match   c2UserType    "\<[A-Z]\w*\>"
syn match   c2Number      "\<\d[0-9_]*\>"
syn match   c2Number      "\<0[xX][0-9a-fA-F_]\+\>"
syn match   c2Number      "\<0[bB][01_]\+\>"
syn match   c2Float       "\<\d[0-9_]*\.\d[0-9_]*\([eE][+-]\=\d\+\)\=\>"
syn match   c2Float       "\<\d[0-9_]*[eE][+-]\=\d\+\>"
syn match   c2Operator    "->\|\.\.\|[-+*/%&|^~!<>=?@]"
syn match   c2Attribute   "@\s*\(kernel\|grad\|checkpoint\|export\)\>"   " after c2Operator so it wins at `@`
syn match   c2Escape      "\\[ntr0\"\\]" contained
syn region  c2String      start=+"+ skip=+\\"+ end=+"+ contains=c2Escape
syn keyword c2Todo        TODO FIXME XXX NOTE contained
syn match   c2DocComment  "///.*$" contains=c2Todo
syn match   c2Comment     "//[^/].*$\|//$" contains=c2Todo
syn region  c2Comment     start="/\*" end="\*/" contains=c2Todo

hi def link c2Control    Conditional
hi def link c2Storage    StorageClass
hi def link c2Structure  Structure
hi def link c2Function   Keyword
hi def link c2Boolean    Boolean
hi def link c2Type       Type
hi def link c2UserType   Type
hi def link c2TypeName   Type
hi def link c2FuncName   Function
hi def link c2Builtin    Function
hi def link c2Attribute  PreProc
hi def link c2Number     Number
hi def link c2Float      Float
hi def link c2Operator   Operator
hi def link c2String     String
hi def link c2Escape     SpecialChar
hi def link c2Comment    Comment
hi def link c2DocComment SpecialComment
hi def link c2Todo       Todo

let b:current_syntax = "c2"
