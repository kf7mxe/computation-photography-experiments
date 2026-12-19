package com.kf7mxe.prescent.sdk

actual fun getDefaultServerBackend(): ApiOption {
    // Both dev (vite proxies /api to the test backend) and deployed builds talk to their
    // own origin, so SameServer is correct everywhere. Local remains a manual option.
    return ApiOption.SameServer
}