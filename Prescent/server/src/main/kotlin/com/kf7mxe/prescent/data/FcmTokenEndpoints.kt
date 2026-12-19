package com.kf7mxe.prescent.data

import com.lightningkite.lightningserver.ForbiddenException
import com.lightningkite.lightningserver.auth.id
import com.lightningkite.lightningserver.auth.require
import com.lightningkite.lightningserver.definition.builder.ServerBuilder
import com.lightningkite.lightningserver.http.post
import com.lightningkite.lightningserver.pathing.arg1
import com.lightningkite.lightningserver.typed.*
import com.kf7mxe.prescent.*
import com.kf7mxe.prescent.UserAuth.RoleCache.userRole
import com.lightningkite.services.database.*
import com.lightningkite.services.notifications.Notification
import com.lightningkite.services.notifications.NotificationData

object FcmTokenEndpoints : ServerBuilder() {
    val info = Server.database.modelInfo(
        auth = UserAuth.require(),
        tableName = "FcmToken",
        permissions = {
            val admin = Condition(auth.userRole() >= UserRole.Admin)
            val mine = condition<FcmToken> { it.user eq auth.id }
            ModelPermissions(
                create = admin or mine,
                read = admin or mine,
                update = admin or mine,
                delete = admin or mine,
            )
        })

    val rest = path include ModelRestEndpoints(info)

    val registerEndpoint = path.path("register").post bind ApiHttpHandler(
        summary = "Register Token",
        auth = UserAuth.require(),
        implementation = { id: FcmToken.ID ->
            // Claude: a token already registered to someone else must not be re-assigned by whoever knows its id
            val existing = info.table().get(id)
            if (existing != null && existing.user != auth.id) throw ForbiddenException("This token belongs to another user.")
            info.table().upsertOne(
                condition { it._id eq id },
                modification { it.user assign auth.id },
                FcmToken(id, auth.id, userAgent = request.headers["User-Agent"]?.root ?: "?")
            )
        }
    )
    val clearEndpoint = rest.detailPath.path("clear").post bind ApiHttpHandler(
        summary = "Clear Token",
        auth = UserAuth.require(),
        implementation = { _: Unit ->
            val token = info.table().get(request.arg1)
            if (token != null && token.user != auth.id && auth.userRole() < UserRole.Admin) {
                throw ForbiddenException("You don't own this token.")
            }
            info.table().deleteOneById(request.arg1)
        }
    )

    val testEndpoint = rest.detailPath.path("test").post bind ApiHttpHandler(
        summary = "Test In-App Notifications",
        auth = UserAuth.require(),
        implementation = { _: Unit ->
            val token = info.table().getOrNotFound(request.arg1)
            if (token.user != auth.id && auth.userRole() < UserRole.Admin) throw ForbiddenException("You don't own this token.")
            Server.notifications().send(
                listOf(token._id.raw), NotificationData(
                    notification = Notification(
                        title = "Test Notification",
                        body = "This is the test notification you requested.",
                        link = Server.webUrl()
                    )
                )
            )
            "Notification sent"
        }
    )
}