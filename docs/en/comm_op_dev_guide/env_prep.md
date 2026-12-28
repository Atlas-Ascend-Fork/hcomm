# Environment Setup

<!-- md-trans-meta sourceCommit=4a5976c86b3b379d6c13050dfb9f5bbfc211bb8b translatedAt=2026-12-07T11:06:20.310Z pushedAt=2026-12-18T03:16:17.630Z nl=2 -->

1. Install the driver, firmware, and CANN software package.

    The development and use of HCCL communication operators depend on the CANN software package. For detailed installation steps, see [CANN Software Installation](https://hiascend.com/document/redirect/CannCommunityInstSoftware).

2. Set the environment variables.

    Before building and running the program, you need to set the CANN software environment variables.

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    ```

    **/usr/local/Ascend** is the default installation path of CANN for the **root** user. If you install CANN as a non-root user or in a custom path, replace it with the actual path.
