# CCU_WHILE

<!-- md-trans-meta sourceCommit=cca54d1cd891f10b71bb835d788da440620115a5 translatedAt=2026-09-28T08:01:35.213Z pushedAt=2026-09-30T06:24:30.280Z -->

## Supported Products

<!-- npu="960" id6 -->
- Ascend 960DT products: Supported
<!-- end id6 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->

## Description

`CCU_WHILE` is a preprocessor macro that supports two semantics, which are automatically distinguished by whether a `CCU_DO` precedes it:

1. Standalone while loop: `CCU_WHILE(condExpr) { body }` - When no `CCU_DO` precedes `CCU_WHILE`, it acts as a normal while loop: the condition is evaluated first in each iteration, and the body is executed only when the condition is met.
2. do-while termination: `CCU_DO { body } CCU_WHILE(condExpr);` - When a `CCU_DO` precedes `CCU_WHILE`, it acts as the termination of a do-while loop: the condition is evaluated after the body is executed, and if the condition is met, it returns to the beginning of the loop.

The two semantics are completely transparent to users, and the syntax is consistent with the C++ standard while/do-while. For the do-while usage, see [CCU_DO](CCU_DO.md).

## Macro Syntax

```cpp
// Semantics 1: standalone while loop.
CCU_WHILE(condExpr) {
    // body
}

// Semantics 2: do-while termination (must immediately follow CCU_DO { }).
CCU_DO {
    // body
} CCU_WHILE(condExpr);
```

## Parameters

| Parameter | Description |
| --- | --- |
| condExpr | Conditional expression of the type `hcomm::ccu::CondExpr`. It supports six comparison operators: `==`, `!=`, `<`, `<=`, `>`, and `>=`. On Ascend 960DT products, all six operators support comparison with an immediate and with a Variable (rvalue). Ascend 950PR&950DT products support only `==` and `!=`, and comparison only with an immediate. The condition is evaluated by the CCU hardware at runtime. |

For the definition and generation of `CondExpr`, see [CCU_IF](CCU_IF.md#parameters).

## Return Value

`CCU_WHILE` is a preprocessor macro and does not return [CcuResult](../../../datatype_definition/CcuResult.md) by itself. If an internal error occurs after macro expansion (such as duplicate labels or an invalid handle), `CCU_E_PARA`/`CCU_E_NOT_FOUND` may be generated. In this case, the macro does not throw an exception or block registration: on failure, the body is skipped, but registration still succeeds. Errors are not fed back through the return value, so pay attention to this during debugging.

Note: This does not apply when `CCU_WHILE` is used inside a hardware Loop body: the macro is intercepted and an exception carrying `CCU_E_INTERNAL` is thrown when the loop body exits (caught uniformly at the kernel registration entry, and the registration API returns `CCU_E_INTERNAL`).

## Constraints

- `CCU_WHILE(condExpr)` must be immediately followed by a loop code block enclosed in {}.
- For the Ascend 950PR&950DT products, `condExpr` of `CCU_WHILE` supports only the `==` and `!=` judgment modes, and only comparison with an immediate.
- Ascend 950PR&950DT products do not support comparison between two variables. On Ascend 960DT products, comparison with a Variable (rvalue) is supported.
- When used as a standalone while loop, `CCU_WHILE` can be nested, and an inner `CCU_WHILE` can be used inside the body of an outer `CCU_WHILE`.
- `CCU_WHILE` (standalone while) can be nested in combination with `CCU_IF`.
- `CCU_WHILE` (regardless of its semantics) cannot be used inside the body lambda of `ccu::Loop`; software branches/loops are not supported inside a hardware loop body. Otherwise, the call is intercepted, and an exception carrying `CCU_E_INTERNAL` is thrown when the loop body exits (caught uniformly at the kernel registration entry, and the registration API returns `CCU_E_INTERNAL`).

## Example

```cpp
using namespace hcomm::ccu;

// Scenario: standalone while loop that iterates the counter 10 times.
CcuResult MyKernel(CcuKernelArg arg) {
    Variable counter, limit, one;
    counter = 0;
    limit = 10;
    one = 1;

    CCU_WHILE(counter != limit) {
        // Loop body.
        counter = counter + one;
    }

    return CCU_SUCCESS;
}
```
